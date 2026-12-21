#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

// 统一使用小型单通道图像，RAII vector 管理像素。
struct Image {
    int w, h;
    std::vector<std::uint8_t> pixels;
    static std::size_t area(int w, int h) {
        if (w <= 0 || h <= 0) throw std::invalid_argument("image shape");
        auto a = static_cast<std::uint64_t>(w) * static_cast<std::uint64_t>(h);
        // 仅为教学练习限制内存，生产版需使用统一预算。
        if (a > 16ULL*1024*1024) throw std::length_error("lab image limit");
        return static_cast<std::size_t>(a);
    }
    Image(int width, int height) : w(width), h(height), pixels(area(w,h)) {}
    std::uint8_t& at(int x, int y) {
        if (x<0 || x>=w || y<0 || y>=h) throw std::out_of_range("pixel");
        return pixels.at(static_cast<std::size_t>(y)*w+x);
    }
    std::uint8_t at(int x, int y) const {
        if (x<0 || x>=w || y<0 || y>=h) throw std::out_of_range("pixel");
        return pixels.at(static_cast<std::size_t>(y)*w+x);
    }
};

struct Spec { int scale=4, max_input=512; };
int scaled(int n, int r) {
    if (n<=0 || r<=0 || n>std::numeric_limits<int>::max()/r)
        throw std::overflow_error("scaled shape");
    return n*r;
}
class Engine {
public:
    virtual ~Engine() = default;
    virtual Spec spec() const noexcept = 0;
    virtual Image infer(const Image& in) = 0;
};
class FakeEngine final : public Engine {
    Spec s_;
public:
    explicit FakeEngine(Spec s={}) : s_(s) {
        if(s_.scale<=0 || s_.max_input<=0) throw std::invalid_argument("spec");
    }
    Spec spec() const noexcept override { return s_; }
    Image infer(const Image& in) override {
        if (in.w>s_.max_input || in.h>s_.max_input)
            throw std::invalid_argument("outside profile");
        Image out(scaled(in.w,s_.scale),scaled(in.h,s_.scale));
        for (int y=0;y<out.h;++y)
            for (int x=0;x<out.w;++x)
                out.at(x,y)=in.at(x/s_.scale,y/s_.scale);
        return out;
    }
};

// 半开区间；输出只复制 core 对应区域。
struct Tile { int x0,y0,x1,y1,ex0,ey0,ex1,ey1; };
std::vector<Tile> plan(int w,int h,int tile,int halo,int maximum) {
    if(w<=0 || h<=0 || tile<=0 || halo<0 || maximum<=0 ||
       static_cast<std::int64_t>(tile)+2LL*halo>maximum)
        throw std::invalid_argument("tile/profile");
    std::vector<Tile> result;
    for(int y=0;y<h;) {
        int y1=y+std::min(tile,h-y);
        for(int x=0;x<w;) {
            int x1=x+std::min(tile,w-x);
            result.push_back({x,y,x1,y1,
                x-std::min(halo,x), y-std::min(halo,y),
                x1+std::min(halo,w-x1), y1+std::min(halo,h-y1)});
            x=x1;
        }
        y=y1;
    }
    return result;
}
Image tiled(Engine& e,const Image& in,int tile,int halo) {
    auto s=e.spec();
    auto tiles=plan(in.w,in.h,tile,halo,s.max_input);
    Image out(scaled(in.w,s.scale),scaled(in.h,s.scale));
    for(const auto& t:tiles) {
        Image crop(t.ex1-t.ex0,t.ey1-t.ey0);
        for(int y=0;y<crop.h;++y)
            for(int x=0;x<crop.w;++x) crop.at(x,y)=in.at(x+t.ex0,y+t.ey0);
        Image sr=e.infer(crop);
        require(sr.w==scaled(crop.w,s.scale) && sr.h==scaled(crop.h,s.scale),"bad shape");
        for(int y=t.y0*s.scale;y<t.y1*s.scale;++y)
            for(int x=t.x0*s.scale;x<t.x1*s.scale;++x)
                out.at(x,y)=sr.at(x-t.ex0*s.scale,y-t.ey0*s.scale);
    }
    return out;
}

template<class T> class Queue {
    std::mutex m_;
    std::condition_variable nonempty_,nonfull_;
    std::deque<T> q_;
    const std::size_t cap_;
    bool closed_=false;
public:
    explicit Queue(std::size_t cap):cap_(cap) {
        if (!cap_) throw std::invalid_argument("zero capacity");
    }
    bool push(T value) {
        std::unique_lock<std::mutex> lock(m_);
        nonfull_.wait(lock,[&]{return closed_ || q_.size()<cap_;});
        if(closed_) return false;
        q_.push_back(std::move(value));
        lock.unlock(); nonempty_.notify_one(); return true;
    }
    std::optional<T> pop() {
        std::unique_lock<std::mutex> lock(m_);
        nonempty_.wait(lock,[&]{return closed_ || !q_.empty();});
        if(q_.empty()) return std::nullopt;
        T value=std::move(q_.front()); q_.pop_front();
        lock.unlock(); nonfull_.notify_one(); return value;
    }
    void close() {
        { std::lock_guard<std::mutex> lock(m_); closed_=true; }
        nonempty_.notify_all(); nonfull_.notify_all();
    }
};
struct Task { int id; Image image; };
Image make_image(int id) {
    Image im(13+id%3,9);
    for(int y=0;y<im.h;++y)
        for(int x=0;x<im.w;++x) im.at(x,y)=static_cast<std::uint8_t>((x+7*y+id)%256);
    return im;
}

// 线程异常通过 exception_ptr 回传；所有已启动线程在所有退出路径 join。
std::vector<int> run_pipeline(int n,bool inject_failure) {
    Queue<Task> input(2),output(2);
    std::vector<int> saved; // 仅 saver 写，主线程 join 后读
    std::mutex err_m;
    std::exception_ptr error;
    auto fail=[&](std::exception_ptr p) {
        { std::lock_guard<std::mutex> lock(err_m); if(!error) error=p; }
        input.close(); output.close();
    };
    std::thread saver,worker,reader;
    auto join=[](std::thread& t){if(t.joinable()) t.join();};
    try {
        saver=std::thread([&]{
            try {
                while(auto task=output.pop()) {
                    auto lr=make_image(task->id);
                    require(task->image.w==lr.w*4 && task->image.h==lr.h*4,"save shape");
                    require(task->image.at(4,4)==lr.at(1,1),"save pixel");
                    saved.push_back(task->id);
                }
            } catch(...) { fail(std::current_exception()); }
        });
        worker=std::thread([&]{
            try {
                std::unique_ptr<Engine> e=std::make_unique<FakeEngine>(Spec{4,16});
                while(auto task=input.pop()) {
                    if(inject_failure && task->id==3) throw std::runtime_error("injected");
                    auto sr=tiled(*e,task->image,8,2);
                    if(!output.push(Task{task->id,std::move(sr)})) break;
                }
            } catch(...) { fail(std::current_exception()); }
            output.close();
        });
        reader=std::thread([&]{
            try {
                for(int i=0;i<n;++i) if(!input.push(Task{i,make_image(i)})) break;
            } catch(...) { fail(std::current_exception()); }
            input.close();
        });
        join(reader); join(worker); join(saver);
    } catch(...) {
        fail(std::current_exception());
        join(reader); join(worker); join(saver);
    }
    if(error) std::rethrow_exception(error);
    return saved;
}
int main() {
    try {
        FakeEngine e(Spec{4,64});
        for(int w:{1,7,8,9,31}) for(int h:{1,8,17}) {
            Image im(w,h);
            for(int y=0;y<h;++y) for(int x=0;x<w;++x) im.at(x,y)=(x+3*y)%256;
            auto ref=e.infer(im);
            auto result=tiled(e,im,8,3);
            require(ref.w==result.w && ref.h==result.h && ref.pixels==result.pixels,"tile mismatch");
            // 覆盖率单独检查，避免零值像素掩盖漏写。
            std::vector<int> cover(Image::area(w,h),0);
            for(const auto& t:plan(w,h,8,3,64))
                for(int y=t.y0;y<t.y1;++y) for(int x=t.x0;x<t.x1;++x)
                    ++cover[static_cast<std::size_t>(y)*w+x];
            require(std::all_of(cover.begin(),cover.end(),[](int k){return k==1;}),"tile coverage");
        }
        bool rejected=false;
        try { (void)plan(20,20,16,1,16); } catch(const std::invalid_argument&) { rejected=true; }
        require(rejected,"profile validation");
        Queue<int> q(1); require(q.push(42),"push"); q.close(); q.close();
        require(!q.push(2),"closed push"); require(q.pop().value()==42,"drain");
        require(!q.pop(),"closed empty");
        auto saved=run_pipeline(30,false);
        require(saved.size()==30,"lost tasks");
        for(int i=0;i<30;++i) require(saved[i]==i,"task order");
        bool failed=false;
        try { (void)run_pipeline(30,true); }
        catch(const std::runtime_error& ex) { failed=std::string(ex.what())=="injected"; }
        require(failed,"failure not propagated");
        std::cout << "PASS: geometry, pixels, queue close, pipeline, failure propagation\n";
        return 0;
    } catch(const std::exception& e) {
        std::cerr << e.what() << '\n'; return 1;
    }
}

