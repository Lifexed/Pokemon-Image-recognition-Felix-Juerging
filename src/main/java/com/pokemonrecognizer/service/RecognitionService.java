package com.pokemonrecognizer.service;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.pokemonrecognizer.model.PokemonResult;
import jakarta.annotation.PostConstruct;
import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.opencv.global.opencv_core;
import org.bytedeco.opencv.global.opencv_dnn;
import org.bytedeco.opencv.global.opencv_imgcodecs;
import org.bytedeco.opencv.global.opencv_imgproc;
import org.bytedeco.opencv.opencv_core.Mat;
import org.bytedeco.opencv.opencv_core.Scalar;
import org.bytedeco.opencv.opencv_core.Size;
import org.bytedeco.opencv.opencv_dnn.Net;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.core.io.ClassPathResource;
import org.springframework.stereotype.Service;

import java.io.BufferedReader;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;

// ONNX-Inferenz via OpenCV DNN: Bild -> Resize -> Blob -> Softmax -> Top-5
@Service
public class RecognitionService {

    private static final Logger log = LoggerFactory.getLogger(RecognitionService.class);

    private static final int INPUT_SIZE = 224;
    private static final int TOP_K      = 5;

    // ImageNet-Norm (wie train.py); Mean in BGR, Std in RGB (nach swapRB)
    private static final Scalar IMAGENET_MEAN_BGR =
            new Scalar(0.406 * 255, 0.456 * 255, 0.485 * 255, 0);
    private static final double[] IMAGENET_STD_RGB = {0.229, 0.224, 0.225};

    private Net                  net;
    private Map<Integer, String> labelMap    = new HashMap<>();  // Idx -> Name
    private Map<String, Integer> dexMap      = new HashMap<>();  // Name -> Dex
    private boolean              modelLoaded = false;

    @PostConstruct
    public void init() {
        loadLabelMap();
        loadDexMap();
        loadModel();
    }

    // label_map.json: {"0":"Abra",...}
    private void loadLabelMap() {
        try {
            ClassPathResource res = new ClassPathResource("models/label_map.json");
            ObjectMapper mapper = new ObjectMapper();
            Map<String, String> raw = mapper.readValue(
                    res.getInputStream(), new TypeReference<>() {});
            raw.forEach((k, v) -> labelMap.put(Integer.parseInt(k), v));
            log.info("Label-Map geladen: {} Klassen", labelMap.size());
        } catch (Exception e) {
            log.error("Fehler beim Laden der Label-Map", e);
        }
    }

    // gen1_labels.txt: Zeile N = Dex N
    private void loadDexMap() {
        try {
            ClassPathResource res = new ClassPathResource("labels/gen1_labels.txt");
            try (BufferedReader reader =
                         new BufferedReader(new InputStreamReader(res.getInputStream()))) {
                String line;
                int dex = 1;
                while ((line = reader.readLine()) != null) {
                    if (!line.isBlank()) {
                        dexMap.put(line.trim(), dex++);
                    }
                }
            }
            log.info("Pokédex geladen: {} Einträge", dexMap.size());
        } catch (Exception e) {
            log.error("Fehler beim Laden der Pokédex-Daten", e);
        }
    }

    private void loadModel() {
        try {
            ClassPathResource res = new ClassPathResource("models/pokemon_classifier.onnx");
            if (!res.exists()) {
                log.warn("Kein ONNX-Modell gefunden — Platzhalter-Modus aktiv");
                return;
            }

            // OpenCV braucht Dateipfad
            Path tmp = Files.createTempFile("pokemon_model_", ".onnx");
            try (InputStream in = res.getInputStream()) {
                Files.write(tmp, in.readAllBytes());
            }

            net = opencv_dnn.readNetFromONNX(tmp.toString());
            net.setPreferableBackend(opencv_dnn.DNN_BACKEND_OPENCV);
            net.setPreferableTarget(opencv_dnn.DNN_TARGET_CPU);
            Files.deleteIfExists(tmp);

            modelLoaded = true;
            log.info("ONNX-Modell geladen — {} Klassen, Inferenz aktiv", labelMap.size());

        } catch (Exception e) {
            log.error("Fehler beim Laden des ONNX-Modells", e);
        }
    }

    public PokemonResult recognize(byte[] imageData) {
        if (!modelLoaded) {
            return buildPlaceholder();
        }
        try {
            return runInference(imageData);
        } catch (Exception e) {
            log.error("Fehler bei der Bilderkennung", e);
            return buildPlaceholder();
        }
    }

    public boolean isModelLoaded() { return modelLoaded; }
    public int     getNumClasses() { return labelMap.size(); }
    public java.util.Collection<String> getLabelNames() { return labelMap.values(); }

    private PokemonResult runInference(byte[] imageData) throws Exception {
        // dekodieren
        Path tmp = Files.createTempFile("poke_input_", ".tmp");
        Files.write(tmp, imageData);
        Mat img = opencv_imgcodecs.imread(tmp.toString());
        Files.deleteIfExists(tmp);

        if (img.empty()) {
            log.warn("Bild konnte nicht dekodiert werden");
            return buildPlaceholder();
        }

        // resize 224x224
        Mat resized = new Mat();
        opencv_imgproc.resize(img, resized, new Size(INPUT_SIZE, INPUT_SIZE));
        img.release();

        // Blob: /255, Mean abziehen, BGR->RGB
        Mat blob = opencv_dnn.blobFromImage(
                resized,
                1.0 / 255.0,
                new Size(INPUT_SIZE, INPUT_SIZE),
                IMAGENET_MEAN_BGR,
                true,   // swapRB
                false,
                opencv_core.CV_32F);
        resized.release();

        // durch Std teilen (kanalweise, RGB)
        applyStdNormalization(blob);

        net.setInput(blob);
        Mat output = net.forward();
        blob.release();

        float[] probs = softmax(output);
        output.release();

        return buildResult(probs);
    }

    // NCHW-Blob kanalweise / Std
    private void applyStdNormalization(Mat blob) {
        int planeSize = INPUT_SIZE * INPUT_SIZE;
        int total = 3 * planeSize;
        float[] data = new float[total];

        try (FloatPointer fp = new FloatPointer(blob.data())) {
            fp.get(data);
            for (int c = 0; c < 3; c++) {
                float std = (float) IMAGENET_STD_RGB[c];
                int offset = c * planeSize;
                for (int i = 0; i < planeSize; i++) {
                    data[offset + i] /= std;
                }
            }
            fp.put(data);
        }
    }

    // stabiles Softmax (Max abziehen)
    private float[] softmax(Mat output) {
        int n = (int) output.total();
        float[] logits = new float[n];
        try (FloatPointer fp = new FloatPointer(output.data())) {
            fp.get(logits);
        }

        float max = Float.NEGATIVE_INFINITY;
        for (float v : logits) { if (v > max) max = v; }

        float sum = 0;
        float[] exp = new float[n];
        for (int i = 0; i < n; i++) {
            exp[i] = (float) Math.exp(logits[i] - max);
            sum += exp[i];
        }
        for (int i = 0; i < n; i++) exp[i] /= sum;
        return exp;
    }

    // Top-5 aus Softmax
    private PokemonResult buildResult(float[] probs) {
        Integer[] indices = new Integer[probs.length];
        for (int i = 0; i < indices.length; i++) indices[i] = i;
        Arrays.sort(indices, (a, b) -> Float.compare(probs[b], probs[a]));

        List<PokemonResult> top5 = new ArrayList<>();
        for (int rank = 1; rank <= TOP_K && rank < indices.length; rank++) {
            int    idx  = indices[rank];
            String name = labelMap.getOrDefault(idx, "Unknown");
            top5.add(new PokemonResult(name, dexNumber(name), probs[idx], List.of()));
        }

        int    bestIdx  = indices[0];
        String bestName = labelMap.getOrDefault(bestIdx, "Unknown");
        return new PokemonResult(bestName, dexNumber(bestName), probs[bestIdx], top5);
    }

    private int dexNumber(String name) {
        return dexMap.getOrDefault(name, 0);
    }

    // Fallback ohne Modell
    private PokemonResult buildPlaceholder() {
        List<PokemonResult> top5 = new ArrayList<>();
        for (int i = 0; i < Math.min(TOP_K, labelMap.size()); i++) {
            String name = labelMap.getOrDefault(i, "?");
            top5.add(new PokemonResult(name, dexNumber(name), 0.0f, List.of()));
        }
        String first = labelMap.getOrDefault(0, "Unknown");
        return new PokemonResult(first, dexNumber(first), 0.0f, top5);
    }
}
