// Contrôle qualité de la capture, sur la carte redressée : netteté, reflets, exposition, résolution.
// Le but est de pouvoir demander une nouvelle photo avant de lancer l'OCR.
#include <cstdio>

#include <opencv2/imgproc.hpp>

#include "cardsense/vision.hpp"

namespace cardsense {
namespace {
std::string format(const char* pattern, double value, double threshold) {
    char buf[160];
    std::snprintf(buf, sizeof buf, pattern, value, threshold);
    return buf;
}
}  // namespace

QualityReport assessQuality(const cv::Mat& cardBgr, double cardWidthInSource, const QualityThresholds& t) {
    QualityReport report;
    cv::Mat gray;
    cv::cvtColor(cardBgr, gray, cv::COLOR_BGR2GRAY);

    // Netteté : variance du laplacien, calculée à taille fixe pour être comparable d'une photo à l'autre.
    cv::Mat fixed, laplacian;
    cv::resize(gray, fixed, kCardSize, 0, 0, cv::INTER_AREA);
    cv::Laplacian(fixed, laplacian, CV_64F);
    cv::Scalar mean, stddev;
    cv::meanStdDev(laplacian, mean, stddev);
    report.sharpness = stddev[0] * stddev[0];

    cv::meanStdDev(fixed, mean, stddev);
    report.brightness = mean[0];
    report.contrast = stddev[0];

    // Reflet ou surexposition : taches de pixels saturés assez grandes (les petits points blancs
    // isolés sont ignorés). La mesure ne distingue pas un reflet localisé d'une zone claire surexposée.
    cv::Mat saturated;
    cv::threshold(fixed, saturated, 249, 255, cv::THRESH_BINARY);
    cv::morphologyEx(saturated, saturated, cv::MORPH_OPEN, cv::getStructuringElement(cv::MORPH_ELLIPSE, {7, 7}));
    report.glareRatio = cv::countNonZero(saturated) / static_cast<double>(fixed.total());
    report.cardWidthPx = cardWidthInSource;

    if (report.sharpness < t.minSharpness)
        report.issues.push_back(format("image floue (netteté %.0f < %.0f)", report.sharpness, t.minSharpness));
    if (report.glareRatio > t.maxGlareRatio)
        report.issues.push_back(format("zones saturées : reflet ou surexposition (%.1f %% des pixels, max %.1f %%)",
                                       report.glareRatio * 100, t.maxGlareRatio * 100));
    if (report.brightness < t.minBrightness)
        report.issues.push_back(format("image trop sombre (luminosité %.0f < %.0f)", report.brightness, t.minBrightness));
    if (report.brightness > t.maxBrightness)
        report.issues.push_back(format("image surexposée (luminosité %.0f > %.0f)", report.brightness, t.maxBrightness));
    if (cardWidthInSource > 0 && cardWidthInSource < t.minCardWidthPx)
        report.issues.push_back(format("carte trop petite dans l'image (%.0f px de large, min %.0f)", cardWidthInSource,
                                       t.minCardWidthPx));
    return report;
}

}  // namespace cardsense
