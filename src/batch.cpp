#include "cardsense/batch.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <exception>
#include <mutex>
#include <thread>

#include <opencv2/core/utility.hpp>
#include <opencv2/imgcodecs.hpp>

namespace cardsense {
namespace {

// Lance `threads` travailleurs ; chacun crée son Scanner puis prend l'indice suivant tant qu'il en reste.
template <typename Work>
double runWorkers(std::size_t count, const ScanOptions& options, int threads, Work work) {
    // OpenCV parallélise lui-même certaines fonctions : on le limite à un thread par travailleur
    // pour éviter de lancer threads x cœurs threads.
    // Même réglage quel que soit le nombre de travailleurs, pour que la comparaison soit juste.
    const int previous = cv::getNumThreads();
    cv::setNumThreads(1);
    std::atomic<std::size_t> next{0};
    std::exception_ptr failure;
    std::mutex failureMutex;
    const auto start = std::chrono::steady_clock::now();
    {
        std::vector<std::jthread> workers;
        for (int t = 0; t < threads; ++t) {
            workers.emplace_back([&] {
                try {
                    Scanner scanner(options);
                    for (std::size_t i = next++; i < count; i = next++) work(scanner, i);
                } catch (...) {
                    const std::lock_guard lock(failureMutex);
                    if (!failure) failure = std::current_exception();
                }
            });
        }
    }  // les jthread se rejoignent ici
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    cv::setNumThreads(previous);
    if (failure) std::rethrow_exception(failure);
    return seconds;
}

}  // namespace

std::vector<std::filesystem::path> listImages(const std::filesystem::path& directory) {
    std::vector<std::filesystem::path> images;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
        if (!entry.is_regular_file()) continue;
        std::string ext = entry.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp" || ext == ".tif" || ext == ".tiff")
            images.push_back(entry.path());
    }
    std::sort(images.begin(), images.end());
    return images;
}

BatchSummary processBatch(const std::vector<std::filesystem::path>& images, const ScanOptions& options, int threads,
                          const std::function<void(const BatchItem&)>& onItem) {
    threads = std::max(1, threads);
    std::mutex outputMutex;
    std::atomic<std::size_t> succeeded{0};
    const double seconds = runWorkers(images.size(), options, threads, [&](Scanner& scanner, std::size_t i) {
        BatchItem item{images[i], {}, false};
        const cv::Mat image = cv::imread(images[i].string(), cv::IMREAD_COLOR);
        if (image.empty()) {
            item.result = {{"succes", false}, {"erreur", "image illisible"}};
        } else {
            const auto result = scanner.scan(image);
            item.result = toJson(result);
            item.success = result.success();
        }
        item.result["fichier"] = images[i].filename().string();
        succeeded += item.success;
        if (onItem) {
            const std::lock_guard lock(outputMutex);
            onItem(item);
        }
    });
    return {images.size(), succeeded.load(), threads, seconds};
}

BatchSummary processImages(const std::vector<cv::Mat>& images, const ScanOptions& options, int threads,
                           std::vector<bool>* successes) {
    threads = std::max(1, threads);
    std::vector<char> ok(images.size(), 0);  // pas de vector<bool> : écritures concurrentes sur des cases distinctes
    const double seconds = runWorkers(images.size(), options, threads, [&](Scanner& scanner, std::size_t i) {
        ok[i] = scanner.scan(images[i]).success() ? 1 : 0;
    });
    if (successes) successes->assign(ok.begin(), ok.end());
    return {images.size(), static_cast<std::size_t>(std::count(ok.begin(), ok.end(), 1)), threads, seconds};
}

}  // namespace cardsense
