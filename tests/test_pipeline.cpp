// Tests de bout en bout sur des cartes fictives générées : détection, sens, OCR et sommes de contrôle.
#include <gtest/gtest.h>

#include <opencv2/imgproc.hpp>

#include "cardsense/scanner.hpp"
#include "cardsense/synth.hpp"

using namespace cardsense;

namespace {
Scanner& scanner() {
    static Scanner instance([] {
        ScanOptions options;
        options.mrzFontPath = CARDSENSE_FONT "/DejaVuSansMono.ttf";
        options.engine = OcrEngine::Cnn;  // pas d'entraînement au lancement des tests
        options.cnnModelPath = CARDSENSE_FONT "/models/mrz_glyphes_cnn.onnx";
        options.visualTemplatePath = CARDSENSE_FONT "/templates/uto_carte_identite.json";
        return options;
    }());
    return instance;
}
}  // namespace

TEST(Synth, LaMrzGenereeEstValide) {
    CardSynthesizer synth(CARDSENSE_FONT, 7);
    for (int i = 0; i < 20; ++i) {
        const auto lines = mrz::compose(synth.randomIdentity());
        const auto parsed = mrz::parse(lines);
        ASSERT_TRUE(parsed);
        EXPECT_TRUE(parsed.document->checksValid());
        EXPECT_TRUE(parsed.document->corrections.empty());
    }
}

TEST(Synth, MemeGraineMemeImage) {
    CardSynthesizer a(CARDSENSE_FONT, 99), b(CARDSENSE_FONT, 99);
    const auto sa = a.sample(Difficulty::Medium), sb = b.sample(Difficulty::Medium);
    EXPECT_EQ(sa.mrzLines, sb.mrzLines);
    EXPECT_EQ(cv::norm(sa.image, sb.image, cv::NORM_L1), 0.0);
}

TEST(Pipeline, CarteFacileLueEtValidee) {
    CardSynthesizer synth(CARDSENSE_FONT, 2027);
    const auto sample = synth.sample(Difficulty::Easy);
    const auto result = scanner().scan(sample.image);
    ASSERT_TRUE(result.detection);
    ASSERT_TRUE(result.document) << result.error;
    EXPECT_TRUE(result.success());
    EXPECT_EQ(result.document->lines, sample.mrzLines);
    EXPECT_EQ(result.document->documentNumber, sample.identity.documentNumber);
}

TEST(Pipeline, CarteRetourneeRemiseALEndroit) {
    CardSynthesizer synth(CARDSENSE_FONT, 5);
    // On fabrique une photo de carte retournée en tournant une photo facile de 180°.
    auto sample = synth.sample(Difficulty::Easy);
    cv::rotate(sample.image, sample.image, cv::ROTATE_180);
    const auto result = scanner().scan(sample.image);
    ASSERT_TRUE(result.mrzRegion);
    EXPECT_TRUE(result.mrzRegion->upsideDown);
    ASSERT_TRUE(result.document) << result.error;
    EXPECT_EQ(result.document->lines, sample.mrzLines);
}

TEST(Pipeline, ScanDejaRecadreSansFond) {
    CardSynthesizer synth(CARDSENSE_FONT, 11);
    const auto id = synth.randomIdentity();
    const auto lines = mrz::compose(id);
    const cv::Mat card = synth.renderCard(id, lines);
    const auto result = scanner().scan(card);
    ASSERT_TRUE(result.document) << result.error;
    EXPECT_EQ(result.document->lines, lines);
}

TEST(Pipeline, ImageSansCarte) {
    cv::Mat empty(600, 800, CV_8UC3, cv::Scalar(90, 120, 150));
    const auto result = scanner().scan(empty);
    EXPECT_FALSE(result.success());
    EXPECT_FALSE(result.error.empty());
}

TEST(Quality, FlouEtRefletDetectes) {
    CardSynthesizer synth(CARDSENSE_FONT, 3);
    const auto id = synth.randomIdentity();
    const cv::Mat card = synth.renderCard(id, mrz::compose(id));
    EXPECT_TRUE(assessQuality(card, 900).acceptable());

    cv::Mat blurred;
    cv::GaussianBlur(card, blurred, cv::Size(0, 0), 4);
    const auto blurry = assessQuality(blurred, 900);
    EXPECT_FALSE(blurry.acceptable());
    EXPECT_LT(blurry.sharpness, QualityThresholds{}.minSharpness);

    cv::Mat glare = card.clone();
    cv::circle(glare, {500, 300}, 110, cv::Scalar(255, 255, 255), -1);
    EXPECT_GT(assessQuality(glare, 900).glareRatio, QualityThresholds{}.maxGlareRatio);

    EXPECT_FALSE(assessQuality(card, 300).acceptable());  // carte trop petite dans la photo
}
