// Localisation de la MRZ sur la carte redressée.
// Idée : la MRZ est un bloc de 2 ou 3 lignes de caractères à chasse fixe qui occupe presque
// toute la largeur de la carte. Un « black-hat » fait ressortir le texte sombre sur fond clair,
// le gradient horizontal ne garde que les traits verticaux des caractères, puis des fermetures
// morphologiques fusionnent les caractères en lignes et les lignes en un bloc.
#include <algorithm>

#include <opencv2/imgproc.hpp>

#include "cardsense/vision.hpp"

namespace cardsense {
namespace {

struct Block {
    cv::Rect box;
    double score = 0.0;
};

cv::Mat textEnergy(const cv::Mat& gray) {
    cv::Mat blackhat, gradient;
    cv::morphologyEx(gray, blackhat, cv::MORPH_BLACKHAT, cv::getStructuringElement(cv::MORPH_RECT, {31, 15}));
    cv::Sobel(blackhat, gradient, CV_32F, 1, 0, 3);
    gradient = cv::abs(gradient);
    cv::normalize(gradient, gradient, 0, 255, cv::NORM_MINMAX);
    gradient.convertTo(gradient, CV_8U);
    return gradient;
}

std::vector<Block> findBlocks(const cv::Mat& gray, DebugSink* debug) {
    const cv::Mat energy = textEnergy(gray);
    cv::Mat mask;
    cv::morphologyEx(energy, mask, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_RECT, {41, 5}));
    cv::threshold(mask, mask, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    // Fermeture verticale : les 2 ou 3 lignes de la MRZ (interligne ~1,4 x la hauteur des caractères)
    // fusionnent en un seul bloc.
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_RECT, {25, 45}));
    cv::erode(mask, mask, cv::Mat(), {-1, -1}, 2);
    if (debug) debug->add("04_zones_de_texte", mask);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    std::vector<Block> blocks;
    const double W = gray.cols, H = gray.rows;
    for (const auto& c : contours) {
        const cv::Rect r = cv::boundingRect(c);
        const double widthRatio = r.width / W;
        const double heightRatio = r.height / H;
        if (widthRatio < 0.6 || heightRatio < 0.10 || heightRatio > 0.5) continue;
        // Plus le bloc est large et collé à un bord horizontal, plus c'est probablement la MRZ.
        const double edgeDistance = std::min(r.y, gray.rows - (r.y + r.height)) / H;
        const double score = widthRatio + 0.5 * heightRatio - edgeDistance;
        blocks.push_back({r, score});
    }
    std::sort(blocks.begin(), blocks.end(), [](const Block& a, const Block& b) { return a.score > b.score; });
    return blocks;
}

cv::Rect tightColumns(const cv::Mat& ink, const cv::Rect& band) {
    cv::Mat columns;
    cv::reduce(ink(band), columns, 0, cv::REDUCE_MAX);
    int left = 0, right = columns.cols - 1;
    while (left < right && columns.at<uchar>(0, left) == 0) ++left;
    while (right > left && columns.at<uchar>(0, right) == 0) --right;
    return {band.x + left, band.y, right - left + 1, band.height};
}

}  // namespace

std::vector<cv::Rect> splitLines(const cv::Mat& binaryInk, int minLineHeight) {
    cv::Mat rows;
    cv::reduce(binaryInk, rows, 1, cv::REDUCE_SUM, CV_32S);
    const int threshold = std::max(1, static_cast<int>(binaryInk.cols * 255 * 0.03));
    std::vector<cv::Rect> bands;
    int start = -1;
    for (int y = 0; y <= rows.rows; ++y) {
        const bool inked = y < rows.rows && rows.at<int>(y, 0) > threshold;
        if (inked && start < 0) start = y;
        if (!inked && start >= 0) {
            if (y - start >= minLineHeight) bands.emplace_back(0, start, binaryInk.cols, y - start);
            start = -1;
        }
    }
    // Les lignes d'une MRZ ont la même hauteur : on écarte les bandes trop fines (bruit, traits).
    if (bands.size() > 1) {
        std::vector<int> heights;
        for (const auto& b : bands) heights.push_back(b.height);
        std::nth_element(heights.begin(), heights.begin() + heights.size() / 2, heights.end());
        const int medianHeight = heights[heights.size() / 2];
        std::erase_if(bands, [&](const cv::Rect& b) { return b.height < medianHeight / 2; });
    }
    std::vector<cv::Rect> lines;
    for (const auto& band : bands) lines.push_back(tightColumns(binaryInk, band));
    return lines;
}

std::optional<MrzRegion> locateMrz(const cv::Mat& cardBgr, DebugSink* debug) {
    cv::Mat gray;
    cv::cvtColor(cardBgr, gray, cv::COLOR_BGR2GRAY);
    const auto blocks = findBlocks(gray, debug);
    if (blocks.empty()) return std::nullopt;

    MrzRegion region;
    cv::Rect box = blocks.front().box;
    region.upsideDown = box.y + box.height / 2 < gray.rows / 2;
    if (region.upsideDown) {
        cv::rotate(gray, gray, cv::ROTATE_180);
        box = {gray.cols - box.x - box.width, gray.rows - box.y - box.height, box.width, box.height};
    }
    // Marge autour du bloc pour ne pas couper les caractères des bords.
    const int pad = 10;
    box = cv::Rect(box.x - pad, box.y - pad, box.width + 2 * pad, box.height + 2 * pad) & cv::Rect(0, 0, gray.cols, gray.rows);
    region.box = box;

    // Encre = pixels nettement plus sombres que leur voisinage (le fond peut être décoré).
    cv::Mat roi = gray(box), blackhat, ink;
    cv::morphologyEx(roi, blackhat, cv::MORPH_BLACKHAT, cv::getStructuringElement(cv::MORPH_RECT, {31, 31}));
    cv::threshold(blackhat, ink, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    cv::morphologyEx(ink, ink, cv::MORPH_OPEN, cv::getStructuringElement(cv::MORPH_RECT, {2, 2}));
    if (debug) debug->add("05_mrz_encre", ink);

    for (auto line : splitLines(ink, 10)) {
        line.x += box.x;
        line.y += box.y;
        // Petite marge verticale : les jambages ne doivent pas être coupés.
        line = cv::Rect(line.x - 6, line.y - 5, line.width + 12, line.height + 10) & cv::Rect(0, 0, gray.cols, gray.rows);
        region.lines.push_back(line);
    }
    if (region.lines.empty()) return std::nullopt;
    return region;
}

}  // namespace cardsense
