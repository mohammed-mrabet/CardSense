#include <gtest/gtest.h>

#include <fstream>

#include <opencv2/imgcodecs.hpp>

#include "cardsense/batch.hpp"
#include "cardsense/synth.hpp"

using namespace cardsense;

namespace {
ScanOptions testOptions() {
    ScanOptions options;
    options.engine = OcrEngine::Cnn;
    options.cnnModelPath = CARDSENSE_FONT "/models/mrz_glyphes_cnn.onnx";
    options.visualTemplatePath = CARDSENSE_FONT "/templates/uto_carte_identite.json";
    return options;
}
}  // namespace

TEST(Batch, ParalleleIdentiqueAuSequentiel) {
    CardSynthesizer synth(CARDSENSE_FONT, 77);
    std::vector<cv::Mat> images;
    for (int i = 0; i < 6; ++i) images.push_back(synth.sample(i % 2 ? Difficulty::Medium : Difficulty::Easy).image);
    std::vector<bool> sequential, parallel;
    const auto one = processImages(images, testOptions(), 1, &sequential);
    const auto three = processImages(images, testOptions(), 3, &parallel);
    EXPECT_EQ(sequential, parallel);
    EXPECT_EQ(one.succeeded, three.succeeded);
    EXPECT_EQ(three.threads, 3);
    EXPECT_GT(three.imagesPerSecond(), 0.0);
}

TEST(Batch, DossierEtFichiersIllisibles) {
    const auto dir = std::filesystem::temp_directory_path() / "cardsense_lot_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    CardSynthesizer synth(CARDSENSE_FONT, 78);
    cv::imwrite((dir / "a.jpg").string(), synth.sample(Difficulty::Easy).image);
    std::ofstream(dir / "b.png") << "pas une image";
    std::ofstream(dir / "notes.txt") << "ignoré";

    const auto images = listImages(dir);
    ASSERT_EQ(images.size(), 2u);  // .txt ignoré
    std::vector<BatchItem> items;
    const auto summary = processBatch(images, testOptions(), 2, [&](const BatchItem& item) { items.push_back(item); });
    EXPECT_EQ(summary.images, 2u);
    ASSERT_EQ(items.size(), 2u);
    const auto broken = std::find_if(items.begin(), items.end(), [](const auto& i) { return i.path.filename() == "b.png"; });
    EXPECT_FALSE(broken->success);
    EXPECT_EQ(broken->result["erreur"], "image illisible");
    std::filesystem::remove_all(dir);
}
