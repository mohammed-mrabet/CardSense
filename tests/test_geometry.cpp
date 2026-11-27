#include <gtest/gtest.h>

#include <opencv2/imgproc.hpp>

#include "cardsense/vision.hpp"

using namespace cardsense;

TEST(Geometry, OrdreDesCoinsQuelQueSoitLOrdreDEntree) {
    const Quad expected{cv::Point2f{10, 10}, cv::Point2f{110, 12}, cv::Point2f{108, 70}, cv::Point2f{12, 68}};
    std::vector<cv::Point2f> shuffled{expected[2], expected[0], expected[3], expected[1]};
    const Quad ordered = orderCorners(shuffled);
    EXPECT_LT(meanCornerDistance(ordered, expected), 1e-3);
}

TEST(Geometry, CarteTourneeA45Degres) {
    // Losange : le coin « haut-gauche » est celui dont x + y est minimal.
    const Quad q = orderCorners({{50, 0}, {100, 50}, {50, 100}, {0, 50}});
    EXPECT_FLOAT_EQ(q[0].x + q[0].y, 50.f);
    EXPECT_GT(q[1].x, q[0].x);
}

TEST(Geometry, AireEtRapport) {
    const Quad q{cv::Point2f{0, 0}, cv::Point2f{159, 0}, cv::Point2f{159, 100}, cv::Point2f{0, 100}};
    EXPECT_DOUBLE_EQ(quadArea(q), 15900.0);
    EXPECT_NEAR(quadAspectRatio(q), 1.59, 1e-9);
}

TEST(Geometry, CarteDeboutRemiseAlHorizontale) {
    const Quad portrait{cv::Point2f{0, 0}, cv::Point2f{100, 0}, cv::Point2f{100, 159}, cv::Point2f{0, 159}};
    EXPECT_GT(quadAspectRatio(toLandscape(portrait)), 1.0);
}

TEST(Geometry, RedressementDUneCarteEnPerspective) {
    // Un damier dessiné à plat, déformé puis redressé, doit revenir quasiment à l'identique.
    cv::Mat flat(kCardSize, CV_8UC3, cv::Scalar(255, 255, 255));
    for (int y = 0; y < flat.rows; y += 90)
        for (int x = (y / 90) % 2 * 90; x < flat.cols; x += 180) cv::rectangle(flat, {x, y, 90, 90}, {0, 0, 0}, -1);
    const std::array<cv::Point2f, 4> src{cv::Point2f{0, 0}, cv::Point2f{999, 0}, cv::Point2f{999, 630}, cv::Point2f{0, 630}};
    const Quad dst{cv::Point2f{140, 90}, cv::Point2f{1180, 150}, cv::Point2f{1120, 800}, cv::Point2f{90, 720}};
    cv::Mat scene;
    cv::warpPerspective(flat, scene, cv::getPerspectiveTransform(src.data(), dst.data()), {1300, 900});
    const cv::Mat back = warpToCard(scene, dst);
    cv::Mat diff;
    cv::absdiff(back, flat, diff);
    EXPECT_LT(cv::mean(diff)[0], 12.0);
}

TEST(LineSplit, TroisBandesDeTexte) {
    cv::Mat ink = cv::Mat::zeros(200, 600, CV_8U);
    for (int k = 0; k < 3; ++k) cv::rectangle(ink, {40, 20 + k * 60, 520, 30}, cv::Scalar(255), -1);
    cv::rectangle(ink, {0, 190, 600, 2}, cv::Scalar(255), -1);  // trait parasite fin
    const auto lines = splitLines(ink, 8);
    ASSERT_EQ(lines.size(), 3u);
    EXPECT_EQ(lines[0].x, 40);
    EXPECT_EQ(lines[0].width, 520);
}
