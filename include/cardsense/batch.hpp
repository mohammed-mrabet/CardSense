// Traitement d'un lot d'images en parallèle.
// Tesseract et cv::dnn::Net ne sont pas partageables entre threads : chaque thread possède son
// propre Scanner, et les images sont distribuées par un compteur atomique (pas de file à verrou).
#pragma once

#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "cardsense/scanner.hpp"

namespace cardsense {

struct BatchItem {
    std::filesystem::path path;
    nlohmann::json result;  // sortie JSON du scan (ou {"erreur": ...})
    bool success = false;
};

struct BatchSummary {
    std::size_t images = 0;
    std::size_t succeeded = 0;
    int threads = 1;
    double seconds = 0.0;
    double imagesPerSecond() const { return seconds > 0 ? static_cast<double>(images) / seconds : 0.0; }
};

// Images reconnues dans un dossier (jpg, jpeg, png, bmp, tif), triées par nom.
std::vector<std::filesystem::path> listImages(const std::filesystem::path& directory);

// `onItem` est appelé (sous verrou) au fur et à mesure, dans l'ordre d'achèvement.
BatchSummary processBatch(const std::vector<std::filesystem::path>& images, const ScanOptions& options, int threads,
                          const std::function<void(const BatchItem&)>& onItem = {});

// Variante en mémoire, utilisée par le benchmark de débit.
BatchSummary processImages(const std::vector<cv::Mat>& images, const ScanOptions& options, int threads,
                           std::vector<bool>* successes = nullptr);

}  // namespace cardsense
