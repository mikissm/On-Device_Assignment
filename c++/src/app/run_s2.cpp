#include "cli.hpp"
#include <opencv2/imgcodecs.hpp>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <iostream>
#include <thread>
#include <deque>
#include <utility>

using namespace erp;
using Clock = std::chrono::steady_clock;
using Seconds = std::chrono::duration<double>;

namespace {
struct Options {
    fs::path images, out, debug;
    std::string matcher = "hybrid", device = "cuda";
    bool place = true;
};

Options parse(int argc, char** argv) {
    Options o;
    for (int i=1; i<argc; ++i) {
        std::string flag = argv[i];
        if (flag == "--no_place") { o.place=false; continue; }
        if (i+1 >= argc) throw std::runtime_error("값이 필요합니다: " + flag);
        std::string value = argv[++i];
        if (flag=="--images") o.images = value;
        else if (flag=="--out") o.out = value;
        else if (flag=="--debug") o.debug = value;
        else if (flag=="--matcher") o.matcher = value;
        else if (flag=="--device") o.device = value;
        else if (flag=="--backend") {
            if (value != "tensorrt") throw std::runtime_error("--backend tensorrt만 지원합니다");
        }
        else throw std::runtime_error("알 수 없는 옵션: " + flag);
    }
    if (o.images.empty() || o.out.empty()) throw std::runtime_error("--images와 --out이 필요합니다");
    if (o.matcher!="hybrid" && o.matcher!="sift" && o.matcher!="lightglue") throw std::runtime_error("알 수 없는 매처");
    if (o.device!="cpu" && o.device!="cuda") throw std::runtime_error("--device cpu 또는 cuda를 지정하세요");
    if (!o.debug.empty() && fs::weakly_canonical(o.debug) == fs::weakly_canonical(o.out))
        throw std::runtime_error("--debug와 --out에 다른 파일을 지정하세요");
    return o;
}

struct TempDir {
    fs::path path;
    explicit TempDir(fs::path parent) {
        fs::create_directories(parent);
        std::string word = (parent / ".erp-XXXXXX").string();
        if (!mkdtemp(word.data())) throw std::runtime_error("임시 폴더 생성 실패");
        path = word;
    }
    ~TempDir() { std::error_code e; fs::remove_all(path,e); }
};

struct Stage {
    std::string matcher, device;
    double deadlineSecondsFromStart;
    std::string backend = "none";
};

std::deque<Stage> cpuStages() {
    return {{"sift", "cpu", 235}, {"nominal", "cpu", 285}};
}

std::deque<Stage> initialStages(const Options& options) {
    if (options.device == "cpu") return cpuStages();

    std::deque<Stage> stages;
    if (options.matcher != "sift") stages.push_back({options.matcher, "cuda", 190, "tensorrt"});
    stages.push_back({"sift", "cuda", 255});
    stages.push_back({"nominal", "cuda", 285});
    return stages;
}

// The whole run shares one CUDA retry. The nominal stage goes straight to CPU.
void scheduleAfterCudaInitFailure(const Stage& failed, bool& retryAvailable, std::deque<Stage>& remaining) {
    if (failed.matcher == "nominal") {
        remaining = {{"nominal", "cpu", 285}};
    } else if (retryAvailable) {
        retryAvailable = false;
        remaining.push_front(failed);
    } else {
        remaining = cpuStages();
    }
}

double readTimeScale() {
    const char* value = std::getenv("ERP_TIME_SCALE");
    double scale = value ? std::stod(value) : 1.;
    if (!std::isfinite(scale) || scale <= 0 || scale > 1)
        throw std::runtime_error("ERP_TIME_SCALE은 (0, 1] 범위여야 합니다");
    return scale;
}

int attempt(const fs::path& worker, const Options& o, const fs::path& staging,
            const Stage& stage, Clock::time_point deadline) {
    if (Clock::now() >= deadline) return 124;
    pid_t parent = getpid();
    pid_t child = fork();
    if (child < 0) throw std::runtime_error("작업 프로세스 생성 실패");
    if (child == 0) {
        if (prctl(PR_SET_PDEATHSIG, SIGKILL) < 0 || getppid() != parent) _exit(125);
        execl(worker.c_str(), worker.c_str(), o.images.c_str(), staging.c_str(), stage.matcher.c_str(),
              stage.device.c_str(), o.place ? "place" : "no-place", static_cast<char*>(nullptr));
        _exit(127);
    }
    int status=0;
    for (;;) {
        auto done = waitpid(child, &status, WNOHANG);
        if (done == child) return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
        if (done < 0 && errno != EINTR) throw std::runtime_error("작업 프로세스 상태 확인 실패");
        if (Clock::now() >= deadline) {
            kill(child, SIGKILL);
            while (waitpid(child, &status, 0) < 0 && errno == EINTR) {}
            return 124;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
    }
}

struct RunResult {
    std::string matcher = "gray", device = "none", backend = "none";
    std::string details = R"({"registered":0,"placed":0,"hfov_est":null,"assignment":{},"poses":{},"timing":{},"total_sec":0})";
    std::ostringstream trail;
};

bool publishWorkerOutput(const fs::path& candidate, const fs::path& workerJson, const fs::path& out,
                         const Stage& stage, RunResult& result) {
    const cv::Mat decoded = cv::imread(candidate.string(), cv::IMREAD_UNCHANGED);
    std::ifstream stream(workerJson);
    std::string details((std::istreambuf_iterator<char>(stream)), {});
    if (decoded.size() != cv::Size(2048, 1024) || decoded.type() != CV_8UC3 ||
        details.size() <= 2 || details.front() != '{' || details.back() != '}') {
        return false;
    }

    fs::rename(candidate, out);
    result.details = std::move(details);
    result.matcher = stage.matcher;
    result.device = stage.device;
    result.backend = stage.backend;
    return true;
}

RunResult runStages(const Options& options, const fs::path& staging, const fs::path& worker,
                    Clock::time_point start, double timeScale) {
    const auto candidate = staging / "result.png";
    const auto workerJson = staging / "worker.json";
    auto remaining = initialStages(options);
    RunResult result;
    bool retryAvailable = true;
    bool firstAttempt = true;

    while (!remaining.empty()) {
        const Stage stage = remaining.front();
        remaining.pop_front();
        fs::remove(candidate);
        fs::remove(workerJson);
        const auto budgetFromStart = Seconds(stage.deadlineSecondsFromStart * timeScale);
        const auto absoluteDeadline = start + std::chrono::duration_cast<Clock::duration>(budgetFromStart);
        int rc = attempt(worker, options, staging, stage, absoluteDeadline);
        if (rc == 0 && !publishWorkerOutput(candidate, workerJson, options.out, stage, result)) rc = 1;

        if (!firstAttempt) result.trail << ',';
        firstAttempt = false;
        result.trail << "{\"stage\":" << jsonString(stage.matcher) << ",\"dev\":" << jsonString(stage.device)
                     << ",\"backend\":" << jsonString(stage.backend) << ",\"rc\":" << rc
                     << ",\"t\":" << Seconds(Clock::now() - start).count() << '}';
        if (rc == 0) break;

        std::cerr << stage.matcher << '/' << stage.device << " 종료 코드 " << rc << '\n';
        if (rc == 3 && stage.device == "cuda")
            scheduleAfterCudaInitFailure(stage, retryAvailable, remaining);
    }
    return result;
}

void reportResult(const Options& options, const RunResult& result, Clock::time_point start) {
    std::ostringstream meta;
    meta << "{\"matcher\":" << jsonString(result.matcher) << ",\"device\":" << jsonString(result.device)
         << ",\"backend\":" << jsonString(result.backend) << ",\"requested_backend\":" << jsonString("tensorrt")
         << ",\"wall_sec\":" << Seconds(Clock::now() - start).count()
         << ",\"fallback_trail\":[" << result.trail.str() << "]," << result.details.substr(1);
    if (!options.debug.empty()) {
        TempDir tmp(fs::absolute(options.debug).parent_path());
        saveText(tmp.path / "debug.json", meta.str() + "\n");
        fs::rename(tmp.path / "debug.json", options.debug);
    }
    std::cout << "matcher=" << result.matcher << " device=" << result.device << " backend=" << result.backend
              << " wall_sec=" << Seconds(Clock::now() - start).count() << '\n';
}
} // namespace

int main(int argc, char** argv) {
    const auto start = Clock::now();
    try {
        if (argc == 2 && std::string(argv[1]) == "--help") {
            std::cout << "run_s2 --images DIR --out PNG [--debug JSON] [--matcher hybrid|sift|lightglue] [--device cuda|cpu] [--backend tensorrt] [--no_place]\n";
            return 0;
        }
        const Options options = parse(argc, argv);
        TempDir staging(fs::absolute(options.out).parent_path());
        const auto candidate = staging.path / "result.png";
        if (!cv::imwrite(candidate.string(), cv::Mat(1024, 2048, CV_8UC3, cv::Scalar::all(128))))
            throw std::runtime_error("초기 PNG 쓰기 실패");
        fs::rename(candidate, options.out);

        const fs::path worker = fs::canonical("/proc/self/exe").parent_path() / "erp_worker";
        const double timeScale = readTimeScale();
        const auto result = runStages(options, staging.path, worker, start, timeScale);
        reportResult(options, result, start);
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
