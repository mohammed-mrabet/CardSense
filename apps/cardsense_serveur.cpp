// cardsense_serveur : service REST de lecture de MRZ + page de démonstration.
//
//   GET  /                       page de démo (web/index.html)
//   GET  /api/sante              état du service
//   POST /api/scan[?images=1]    photo (multipart « image » ou corps image/jpeg|png) -> résultat JSON
//   GET  /api/exemple?niveau=... photo d'une carte FICTIVE générée à la volée (JPEG)
//
// Les photos reçues sont traitées en mémoire et ne sont jamais enregistrées.
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <thread>

#include <httplib.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "cardsense/scanner.hpp"
#include "cardsense/synth.hpp"
#include "common.hpp"

using namespace cardsense;

namespace {

// Réserve de Scanners : Tesseract et cv::dnn ne sont pas partageables entre threads.
class ScannerPool {
public:
    ScannerPool(const ScanOptions& options, int size) {
        for (int i = 0; i < size; ++i) free_.push_back(std::make_unique<Scanner>(options));
    }

    class Lease {
    public:
        Lease(ScannerPool& pool, std::unique_ptr<Scanner> scanner) : pool_(pool), scanner_(std::move(scanner)) {}
        ~Lease() { pool_.release(std::move(scanner_)); }
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        Scanner& operator*() { return *scanner_; }

    private:
        ScannerPool& pool_;
        std::unique_ptr<Scanner> scanner_;
    };

    Lease acquire() {
        std::unique_lock lock(mutex_);
        available_.wait(lock, [&] { return !free_.empty(); });
        auto scanner = std::move(free_.back());
        free_.pop_back();
        return Lease(*this, std::move(scanner));
    }

private:
    void release(std::unique_ptr<Scanner> scanner) {
        {
            const std::lock_guard lock(mutex_);
            free_.push_back(std::move(scanner));
        }
        available_.notify_one();
    }

    std::mutex mutex_;
    std::condition_variable available_;
    std::vector<std::unique_ptr<Scanner>> free_;
};

std::string base64(const std::vector<uchar>& data) {
    static constexpr char table[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((data.size() + 2) / 3 * 4);
    for (std::size_t i = 0; i < data.size(); i += 3) {
        const unsigned v = static_cast<unsigned>(data[i]) << 16 |
                           (i + 1 < data.size() ? static_cast<unsigned>(data[i + 1]) << 8 : 0u) |
                           (i + 2 < data.size() ? static_cast<unsigned>(data[i + 2]) : 0u);
        out.push_back(table[(v >> 18) & 63]);
        out.push_back(table[(v >> 12) & 63]);
        out.push_back(i + 1 < data.size() ? table[(v >> 6) & 63] : '=');
        out.push_back(i + 2 < data.size() ? table[v & 63] : '=');
    }
    return out;
}

std::string dataUrl(const cv::Mat& image) {
    std::vector<uchar> jpeg;
    cv::imencode(".jpg", image, jpeg, {cv::IMWRITE_JPEG_QUALITY, 85});
    return "data:image/jpeg;base64," + base64(jpeg);
}

void sendError(httplib::Response& res, int status, const std::string& message) {
    res.status = status;
    res.set_content(nlohmann::json{{"succes", false}, {"erreur", message}}.dump(), "application/json; charset=utf-8");
}

std::string readFile(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    std::stringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

}  // namespace

int main(int argc, char** argv) try {
    cli::ensureOpenMpLimit(argv);
    cli::Args args(argc, argv);
    const std::string host = args.option("--hote", "0.0.0.0");
    const int port = std::stoi(args.option("--port", "8080"));
    const int workers = std::stoi(args.option("--workers", std::to_string(std::max(1u, std::thread::hardware_concurrency()))));
    const std::filesystem::path web = args.option("--web", CARDSENSE_WEB_DIR);
    const std::string fonts = cli::fontDirectory(args);
    const ScanOptions options = cli::scanOptions(args, fonts);

    std::cerr << "Chargement de " << workers << " lecteur(s), moteur " << toString(options.engine) << "...\n";
    ScannerPool pool(options, workers);
    CardSynthesizer synth(fonts, 2027);
    std::mutex synthMutex;

    httplib::Server server;
    server.set_payload_max_length(10 * 1024 * 1024);  // 10 Mo par photo

    server.Get("/", [&](const httplib::Request&, httplib::Response& res) {
        const auto page = readFile(web / "index.html");
        if (page.empty()) return sendError(res, 404, "page de démo introuvable (option --web)");
        res.set_content(page, "text/html; charset=utf-8");
    });

    server.Get("/api/sante", [&](const httplib::Request&, httplib::Response& res) {
        res.set_content(nlohmann::json{{"statut", "ok"}, {"moteur", std::string(toString(options.engine))},
                                       {"lecteurs", workers}, {"zone_visuelle", options.crossCheckVisualZone}}
                            .dump(),
                        "application/json; charset=utf-8");
    });

    server.Get("/api/exemple", [&](const httplib::Request& req, httplib::Response& res) {
        const std::string level = req.has_param("niveau") ? req.get_param_value("niveau") : "moyen";
        const Difficulty difficulty = level == "facile" ? Difficulty::Easy
                                    : level == "difficile" ? Difficulty::Hard
                                                           : Difficulty::Medium;
        cv::Mat image;
        {
            const std::lock_guard lock(synthMutex);
            image = synth.sample(difficulty).image;
        }
        std::vector<uchar> jpeg;
        cv::imencode(".jpg", image, jpeg, {cv::IMWRITE_JPEG_QUALITY, 90});
        res.set_header("Cache-Control", "no-store");
        res.set_content(std::string(jpeg.begin(), jpeg.end()), "image/jpeg");
    });

    server.Post("/api/scan", [&](const httplib::Request& req, httplib::Response& res) {
        std::string bytes;
        if (req.is_multipart_form_data()) {
            if (!req.has_file("image")) return sendError(res, 400, "champ « image » manquant");
            bytes = req.get_file_value("image").content;
        } else {
            bytes = req.body;
        }
        if (bytes.empty()) return sendError(res, 400, "aucune image reçue");
        const cv::Mat image = cv::imdecode(std::vector<uchar>(bytes.begin(), bytes.end()), cv::IMREAD_COLOR);
        if (image.empty()) return sendError(res, 415, "format d'image non reconnu (JPEG, PNG...)");
        if (image.cols > 6000 || image.rows > 6000) return sendError(res, 413, "image trop grande (6000 px max)");

        const bool withImages = req.has_param("images") && req.get_param_value("images") == "1";
        DebugSink debug;
        ScanResult result;
        {
            auto lease = pool.acquire();
            result = (*lease).scan(image, withImages ? &debug : nullptr);
        }
        auto json = toJson(result);
        if (withImages) {
            for (const auto& [name, img] : debug.images)
                if (name == "02_carte_detectee" || name == "06_mrz_lignes") json["images"][name] = dataUrl(img);
        }
        res.status = 200;
        res.set_content(json.dump(), "application/json; charset=utf-8");
    });

    std::cerr << "CardSense écoute sur http://" << host << ':' << port << '\n';
    if (!server.listen(host, port)) {
        std::cerr << "Impossible d'écouter sur le port " << port << '\n';
        return 1;
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Erreur : " << e.what() << '\n';
    return 1;
}
