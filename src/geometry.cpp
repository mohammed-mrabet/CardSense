#include <algorithm>
#include <cmath>
#include <numeric>

#include <opencv2/imgproc.hpp>

#include "cardsense/vision.hpp"

namespace cardsense {
namespace {
double distance(cv::Point2f a, cv::Point2f b) { return std::hypot(a.x - b.x, a.y - b.y); }
}  // namespace

Quad orderCorners(std::vector<cv::Point2f> points) {
    // Tri par angle autour du centre : robuste même quand la carte est tournée à 45°.
    const cv::Point2f center =
        std::accumulate(points.begin(), points.end(), cv::Point2f{}) * (1.0f / static_cast<float>(points.size()));
    std::sort(points.begin(), points.end(), [&](cv::Point2f a, cv::Point2f b) {
        return std::atan2(a.y - center.y, a.x - center.x) < std::atan2(b.y - center.y, b.x - center.x);
    });
    // Dans le repère image (y vers le bas), l'ordre angulaire croissant est horaire :
    // on démarre au coin le plus proche du haut-gauche (plus petite somme x + y).
    const auto start = std::min_element(points.begin(), points.end(),
                                        [](cv::Point2f a, cv::Point2f b) { return a.x + a.y < b.x + b.y; });
    std::rotate(points.begin(), start, points.end());
    return {points[0], points[1], points[2], points[3]};
}

double quadArea(const Quad& q) {
    double area = 0.0;
    for (int i = 0; i < 4; ++i) {
        const auto& a = q[i];
        const auto& b = q[(i + 1) % 4];
        area += static_cast<double>(a.x) * b.y - static_cast<double>(b.x) * a.y;
    }
    return std::abs(area) / 2.0;
}

double quadAspectRatio(const Quad& q) {
    const double width = (distance(q[0], q[1]) + distance(q[3], q[2])) / 2.0;
    const double height = (distance(q[0], q[3]) + distance(q[1], q[2])) / 2.0;
    return height > 0 ? width / height : 0.0;
}

double meanCornerDistance(const Quad& a, const Quad& b) {
    double sum = 0.0;
    for (int i = 0; i < 4; ++i) sum += distance(a[i], b[i]);
    return sum / 4.0;
}

Quad toLandscape(const Quad& q) {
    if (quadAspectRatio(q) >= 1.0) return q;
    // Carte tournée d'environ 90° : le côté long devient le haut.
    return {q[3], q[0], q[1], q[2]};
}

cv::Mat warpToCard(const cv::Mat& image, const Quad& quad, cv::Size size) {
    const std::array<cv::Point2f, 4> target{
        cv::Point2f{0.f, 0.f}, cv::Point2f{static_cast<float>(size.width - 1), 0.f},
        cv::Point2f{static_cast<float>(size.width - 1), static_cast<float>(size.height - 1)},
        cv::Point2f{0.f, static_cast<float>(size.height - 1)}};
    const cv::Mat transform = cv::getPerspectiveTransform(quad.data(), target.data());
    cv::Mat card;
    cv::warpPerspective(image, card, transform, size, cv::INTER_CUBIC, cv::BORDER_REPLICATE);
    return card;
}

}  // namespace cardsense
