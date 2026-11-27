// Détection de la carte dans une photo : on cherche un quadrilatère convexe, assez grand,
// dont le rapport largeur / hauteur est proche de celui du format ID-1.
// Deux sources de contours sont essayées (bords de Canny, puis seuillage de la luminosité
// et de la saturation) et le meilleur candidat est retenu.
#include <algorithm>
#include <cmath>

#include <opencv2/imgproc.hpp>

#include "cardsense/vision.hpp"

namespace cardsense {
namespace {

struct Candidate {
    Quad corners;
    double score = 0.0;
    std::string method;
};

double median(const cv::Mat& gray) {
    std::array<int, 256> histogram{};
    for (int y = 0; y < gray.rows; ++y) {
        const auto* row = gray.ptr<uchar>(y);
        for (int x = 0; x < gray.cols; ++x) ++histogram[row[x]];
    }
    const int half = gray.rows * gray.cols / 2;
    int cumulative = 0;
    for (int v = 0; v < 256; ++v) {
        cumulative += histogram[static_cast<std::size_t>(v)];
        if (cumulative >= half) return v;
    }
    return 127;
}

std::optional<std::vector<cv::Point2f>> approximateQuad(const std::vector<cv::Point>& contour) {
    std::vector<cv::Point> hull;
    cv::convexHull(contour, hull);
    const double perimeter = cv::arcLength(hull, true);
    for (double epsilon = 0.01; epsilon <= 0.08; epsilon += 0.005) {
        std::vector<cv::Point> approx;
        cv::approxPolyDP(hull, approx, epsilon * perimeter, true);
        if (approx.size() == 4 && cv::isContourConvex(approx)) {
            std::vector<cv::Point2f> points;
            for (const auto& p : approx) points.emplace_back(static_cast<float>(p.x), static_cast<float>(p.y));
            return points;
        }
        if (approx.size() < 4) break;
    }
    return std::nullopt;
}

int cornersOnBorder(const Quad& quad, cv::Size size) {
    int count = 0;
    for (const auto& p : quad)
        count += p.x < 3 || p.y < 3 || p.x > static_cast<float>(size.width - 4) || p.y > static_cast<float>(size.height - 4);
    return count;
}

void collectCandidates(const cv::Mat& edges, double imageArea, const DetectorOptions& options,
                       const std::string& method, std::vector<Candidate>& out) {
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(edges, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    std::sort(contours.begin(), contours.end(),
              [](const auto& a, const auto& b) { return cv::contourArea(a) > cv::contourArea(b); });
    if (contours.size() > 8) contours.resize(8);

    for (const auto& contour : contours) {
        const double contourArea = cv::contourArea(contour);
        if (contourArea < options.minAreaRatio * imageArea) break;
        const auto points = approximateQuad(contour);
        if (!points) continue;
        const Quad quad = toLandscape(orderCorners(*points));
        const double area = quadArea(quad);
        // Le cadre de l'image elle-même n'est pas une carte.
        if (area > 0.92 * imageArea || cornersOnBorder(quad, edges.size()) >= 2) continue;
        const double aspect = quadAspectRatio(quad);
        const double aspectError = std::abs(aspect - kId1AspectRatio) / kId1AspectRatio;
        // La perspective déforme le rapport : on tolère un écart, pénalisé dans le score.
        if (aspectError > options.aspectTolerance * 1.8) continue;
        const double fill = std::min(1.0, contourArea / area);  // le contour remplit-il le quadrilatère ?
        const double areaScore = std::min(1.0, area / imageArea / 0.35);
        const double score = 0.45 * areaScore + 0.35 * fill + 0.20 * std::max(0.0, 1.0 - aspectError / options.aspectTolerance);
        out.push_back({quad, score, method});
    }
}

// Affinage sous-pixel des coins (cv::cornerSubPix), borné pour ne pas « sauter » sur un motif voisin.
void refineCorners(const cv::Mat& gray, Quad& quad) {
    std::vector<cv::Point2f> points(quad.begin(), quad.end());
    const cv::Rect bounds(0, 0, gray.cols, gray.rows);
    for (const auto& p : points)
        if (!bounds.contains(cv::Point(static_cast<int>(p.x), static_cast<int>(p.y)))) return;
    cv::cornerSubPix(gray, points, cv::Size(5, 5), cv::Size(-1, -1),
                     cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 20, 0.05));
    // L'affinage ne doit pas déplacer un coin de plus de quelques pixels.
    for (int i = 0; i < 4; ++i)
        if (std::hypot(points[i].x - quad[i].x, points[i].y - quad[i].y) < 6.0f) quad[i] = points[i];
}

// Part des points d'un segment qui tombent sur un bord (carte de contours dilatée).
double edgeSupport(const cv::Mat& edges, cv::Point2f a, cv::Point2f b) {
    const int steps = std::max(2, static_cast<int>(cv::norm(b - a) / 2));
    int hits = 0, total = 0;
    for (int i = 0; i <= steps; ++i) {
        const cv::Point2f p = a + (b - a) * (static_cast<float>(i) / static_cast<float>(steps));
        const cv::Point q(cvRound(p.x), cvRound(p.y));
        if (q.x < 0 || q.y < 0 || q.x >= edges.cols || q.y >= edges.rows) continue;
        ++total;
        hits += edges.at<uchar>(q) > 0;
    }
    return total ? static_cast<double>(hits) / total : 0.0;
}

// Contrainte du format ID-1 : si le quadrilatère est nettement trop allongé, une bande de la carte
// (souvent un bandeau sombre sur un fond sombre) a été perdue. On prolonge les deux côtés
// concernés jusqu'au rapport 1,586, dans le sens où les bords prolongés existent vraiment dans l'image.
void completeMissingStrip(const cv::Mat& edges, Quad& q) {
    const double aspect = quadAspectRatio(q);
    if (aspect > kId1AspectRatio * 1.06) {
        const auto factor = static_cast<float>(aspect / kId1AspectRatio);
        const Quad up{q[3] + (q[0] - q[3]) * factor, q[2] + (q[1] - q[2]) * factor, q[2], q[3]};
        const Quad down{q[0], q[1], q[1] + (q[2] - q[1]) * factor, q[0] + (q[3] - q[0]) * factor};
        const double supportUp = (edgeSupport(edges, q[0], up[0]) + edgeSupport(edges, q[1], up[1])) / 2;
        const double supportDown = (edgeSupport(edges, q[3], down[3]) + edgeSupport(edges, q[2], down[2])) / 2;
        const double best = std::max(supportUp, supportDown);
        if (best > 0.45) q = supportUp >= supportDown ? up : down;
    } else if (aspect < kId1AspectRatio / 1.06) {
        const auto factor = static_cast<float>(kId1AspectRatio / aspect);
        const Quad left{q[1] + (q[0] - q[1]) * factor, q[1], q[2], q[2] + (q[3] - q[2]) * factor};
        const Quad right{q[0], q[0] + (q[1] - q[0]) * factor, q[3] + (q[2] - q[3]) * factor, q[3]};
        const double supportLeft = (edgeSupport(edges, q[0], left[0]) + edgeSupport(edges, q[3], left[3])) / 2;
        const double supportRight = (edgeSupport(edges, q[1], right[1]) + edgeSupport(edges, q[2], right[2])) / 2;
        if (std::max(supportLeft, supportRight) > 0.45) q = supportLeft >= supportRight ? left : right;
    }
}

}  // namespace

std::optional<Detection> detectCard(const cv::Mat& bgr, const DetectorOptions& options, DebugSink* debug) {
    if (bgr.empty()) return std::nullopt;
    const double scale = bgr.cols > options.workingWidth ? static_cast<double>(options.workingWidth) / bgr.cols : 1.0;
    cv::Mat small;
    cv::resize(bgr, small, cv::Size(), scale, scale, cv::INTER_AREA);
    const double imageArea = static_cast<double>(small.cols) * small.rows;

    cv::Mat gray, blurred;
    cv::cvtColor(small, gray, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray, blurred, cv::Size(5, 5), 0);

    std::vector<Candidate> candidates;

    // 1. Contours de Canny sur chaque canal couleur : un bandeau bleu foncé sur un bureau violet
    //    a la même luminosité que le fond, mais pas la même couleur. Seuils calés sur la médiane.
    cv::Mat colorBlurred;
    cv::GaussianBlur(small, colorBlurred, cv::Size(5, 5), 0);
    std::vector<cv::Mat> bgr3;
    cv::split(colorBlurred, bgr3);
    cv::Mat edges = cv::Mat::zeros(gray.size(), CV_8U);
    for (const auto& channel : bgr3) {
        const double mc = median(channel);
        cv::Mat e;
        cv::Canny(channel, e, std::max(10.0, 0.66 * mc * 0.5), std::max(30.0, std::min(255.0, 1.33 * mc)));
        edges |= e;
    }
    cv::morphologyEx(edges, edges, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_RECT, {7, 7}));
    cv::dilate(edges, edges, cv::getStructuringElement(cv::MORPH_RECT, {3, 3}));
    if (debug) debug->add("01_bords", edges);
    collectCandidates(edges, imageArea, options, "contours", candidates);

    // 2. Seuillage : la carte se détache souvent du fond par sa luminosité ou sa couleur.
    cv::Mat hsv;
    cv::cvtColor(small, hsv, cv::COLOR_BGR2HSV);
    std::vector<cv::Mat> channels;
    cv::split(hsv, channels);
    for (const auto& [channel, name] : {std::pair{blurred, "seuillage-luminosite"}, std::pair{channels[1], "seuillage-saturation"}}) {
        cv::Mat mask;
        cv::threshold(channel, mask, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
        for (int invert = 0; invert < 2; ++invert) {
            cv::Mat m2 = invert ? 255 - mask : mask;
            cv::morphologyEx(m2, m2, cv::MORPH_OPEN, cv::getStructuringElement(cv::MORPH_RECT, {9, 9}));
            cv::morphologyEx(m2, m2, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_RECT, {25, 25}));
            collectCandidates(m2, imageArea, options, name, candidates);
        }
    }

    if (candidates.empty()) return std::nullopt;
    auto best = *std::max_element(candidates.begin(), candidates.end(),
                                  [](const Candidate& a, const Candidate& b) { return a.score < b.score; });
    // Contours fins (seuils bas) pour vérifier les bords prolongés.
    cv::Mat fineEdges = cv::Mat::zeros(gray.size(), CV_8U);
    for (const auto& channel : bgr3) {
        cv::Mat e;
        cv::Canny(channel, e, 15, 45);
        fineEdges |= e;
    }
    cv::dilate(fineEdges, fineEdges, cv::getStructuringElement(cv::MORPH_RECT, {5, 5}));
    completeMissingStrip(fineEdges, best.corners);
    refineCorners(blurred, best.corners);

    if (debug) {
        cv::Mat overlay = small.clone();
        for (int i = 0; i < 4; ++i)
            cv::line(overlay, best.corners[i], best.corners[(i + 1) % 4], {40, 200, 40}, 3, cv::LINE_AA);
        cv::circle(overlay, best.corners[0], 9, {0, 0, 255}, -1, cv::LINE_AA);  // coin haut-gauche
        debug->add("02_carte_detectee", overlay);
    }

    Detection detection{best.corners, best.score, best.method};
    for (auto& p : detection.corners) p *= static_cast<float>(1.0 / scale);
    return detection;
}

}  // namespace cardsense
