// Classifieurs de glyphes : mesurés sur des glyphes générés avec une graine jamais vue à l'entraînement.
#include <gtest/gtest.h>

#include "cardsense/glyphs.hpp"

using namespace cardsense;

namespace {
double accuracy(const GlyphRecognizer& recognizer, const GlyphDataset& dataset) {
    const auto predictions = recognizer.classify(dataset.cells);
    int correct = 0;
    for (std::size_t i = 0; i < predictions.size(); ++i)
        correct += predictions[i].character == kMrzAlphabet[static_cast<std::size_t>(dataset.labels[i])];
    return static_cast<double>(correct) / static_cast<double>(predictions.size());
}
}  // namespace

TEST(Glyphs, JeuDeDonneesEquilibre) {
    const auto dataset = generateGlyphDataset(CARDSENSE_FONT "/DejaVuSansMono.ttf", 5, 3);
    EXPECT_EQ(dataset.cells.size(), kMrzAlphabet.size() * 3);
    EXPECT_EQ(normalizeGlyph(dataset.cells.front()).size(), kGlyphSize);
}

TEST(Glyphs, CnnOnnxPrecisSurDesGlyphesInedits) {
    const CnnGlyphRecognizer cnn(CARDSENSE_FONT "/models/mrz_glyphes_cnn.onnx");
    const auto dataset = generateGlyphDataset(CARDSENSE_FONT "/DejaVuSansMono.ttf", 4242, 20);
    EXPECT_GT(accuracy(cnn, dataset), 0.95);
    const auto p = cnn.classify({dataset.cells.front()}).front();
    EXPECT_GT(p.confidence, 0.f);
    EXPECT_LE(p.confidence, 1.f);
}

TEST(Glyphs, CaseVideLueCommeRemplissage) {
    const CnnGlyphRecognizer cnn(CARDSENSE_FONT "/models/mrz_glyphes_cnn.onnx");
    const cv::Mat blank(40, 24, CV_8U, cv::Scalar(255));
    EXPECT_EQ(cnn.classify({blank}).front().character, '<');
}

TEST(Glyphs, SvmEntraineEnCpp) {
    const auto svm = SvmGlyphRecognizer::train(CARDSENSE_FONT "/DejaVuSansMono.ttf", 1, 40);
    const auto dataset = generateGlyphDataset(CARDSENSE_FONT "/DejaVuSansMono.ttf", 4242, 10);
    EXPECT_GT(accuracy(*svm, dataset), 0.85);
}
