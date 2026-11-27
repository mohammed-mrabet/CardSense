// Briques de traitement d'image : géométrie de la carte, détection, contrôle qualité
// et localisation de la MRZ. Toutes les fonctions acceptent une image BGR (OpenCV).
#pragma once

#include <array>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

namespace cardsense {

// Format ID-1 (carte bancaire, carte d'identité) : 85,60 x 53,98 mm.
inline constexpr double kId1AspectRatio = 85.60 / 53.98;
inline const cv::Size kCardSize{1000, 631};

// Images intermédiaires enregistrées à la demande (option --debug de la CLI).
struct DebugSink {
    std::vector<std::pair<std::string, cv::Mat>> images;
    void add(std::string name, const cv::Mat& image) { images.emplace_back(std::move(name), image.clone()); }
};

// ---------- Géométrie ----------

// Coins dans l'ordre : haut-gauche, haut-droit, bas-droit, bas-gauche.
using Quad = std::array<cv::Point2f, 4>;

Quad orderCorners(std::vector<cv::Point2f> points);
double quadArea(const Quad& quad);
// Largeur moyenne / hauteur moyenne des côtés opposés.
double quadAspectRatio(const Quad& quad);
// Distance moyenne entre coins correspondants (en pixels).
double meanCornerDistance(const Quad& a, const Quad& b);
// Si la carte est « debout » (plus haute que large), décale les coins pour la remettre à l'horizontale.
Quad toLandscape(const Quad& quad);
cv::Mat warpToCard(const cv::Mat& image, const Quad& quad, cv::Size size = kCardSize);

// ---------- Détection de la carte ----------

struct DetectorOptions {
    int workingWidth = 960;          // l'image est réduite à cette largeur pour la détection
    double minAreaRatio = 0.06;      // surface minimale de la carte / surface de l'image
    double aspectTolerance = 0.22;   // écart relatif accepté au rapport 1,586
};

struct Detection {
    Quad corners;           // dans le repère de l'image d'origine
    double score = 0.0;     // 0..1
    std::string method;     // « contours », « seuillage » ...
};

std::optional<Detection> detectCard(const cv::Mat& bgr, const DetectorOptions& options = {},
                                    DebugSink* debug = nullptr);

// ---------- Qualité de la capture ----------

struct QualityThresholds {
    double minSharpness = 60.0;      // variance du laplacien sur la carte redressée
    double maxGlareRatio = 0.02;     // part des pixels saturés (reflet)
    double minBrightness = 60.0;
    double maxBrightness = 225.0;
    double minCardWidthPx = 450.0;   // largeur de la carte dans l'image d'origine
};

struct QualityReport {
    double sharpness = 0.0;
    double glareRatio = 0.0;
    double brightness = 0.0;
    double contrast = 0.0;
    double cardWidthPx = 0.0;
    std::vector<std::string> issues;  // problèmes lisibles par un humain
    bool acceptable() const { return issues.empty(); }
};

QualityReport assessQuality(const cv::Mat& cardBgr, double cardWidthInSource,
                            const QualityThresholds& thresholds = {});

// ---------- Localisation de la MRZ ----------

struct MrzRegion {
    cv::Rect box;                 // zone MRZ dans la carte redressée
    std::vector<cv::Rect> lines;  // une boîte par ligne de texte, de haut en bas
    bool upsideDown = false;      // la carte était retournée (MRZ trouvée en haut)
};

// Cherche le bloc de texte large et régulier en bas de la carte. Si la carte est
// retournée, `upsideDown` vaut true et les boîtes sont exprimées dans l'image tournée de 180°.
std::optional<MrzRegion> locateMrz(const cv::Mat& cardBgr, DebugSink* debug = nullptr);

// Découpe un bloc MRZ binarisé en lignes à l'aide du profil horizontal.
std::vector<cv::Rect> splitLines(const cv::Mat& binaryInk, int minLineHeight = 8);

}  // namespace cardsense
