package com.pokemonrecognizer.eval;

import com.pokemonrecognizer.model.PokemonResult;
import com.pokemonrecognizer.service.RecognitionService;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.stream.Collectors;
import java.util.stream.Stream;

// Headless-Auswertung ohne UI.
//   Einzel-Modus: Ordner mit Bildern      -> Detail-CSV + Zusammenfassung
//   Sweep-Modus : Ordner mit Unterordnern -> Vergleichstabelle (Top-1/3/5 + Δ)
// Aufruf: mvn compile exec:java -Dexec.args="testing/images-artwork"
public class BatchEvaluator {

    private static final String[] EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"};
    private static final int      RANKS      = 6;
    private static final String   SEP        = ";";

    public static void main(String[] args) throws Exception {
        // exec:java zerlegt args an Leerzeichen -> wieder zusammenfügen (Pfade mit Leerzeichen)
        Path imageDir = Paths.get(args.length > 0 ? String.join(" ", args) : "testing/images");
        if (!Files.isDirectory(imageDir)) {
            System.err.println("Ordner nicht gefunden: " + imageDir.toAbsolutePath());
            return;
        }

        System.out.println("Lade Modell ...");
        RecognitionService svc = new RecognitionService();
        svc.init();
        if (!svc.isModelLoaded()) {
            System.err.println("FEHLER: Kein ONNX-Modell geladen — Abbruch.");
            return;
        }
        int numClasses = svc.getNumClasses();
        System.out.println("Modell geladen: " + numClasses + " Klassen\n");

        Map<String, String> canonical = new HashMap<>();
        for (String n : svc.getLabelNames()) {
            canonical.put(norm(n), n);
        }
        Map<Integer, String> dexToName = loadDexToName();

        // Modus: direkte Bilder -> Einzel, sonst Sweep über Unterordner
        List<Path> directImages = listImages(imageDir);
        if (!directImages.isEmpty()) {
            runSingle(svc, canonical, dexToName, numClasses, imageDir, directImages);
        } else {
            runSweep(svc, canonical, dexToName, numClasses, imageDir);
        }
    }

    private static void runSingle(RecognitionService svc, Map<String, String> canonical,
                                  Map<Integer, String> dexToName, int numClasses,
                                  Path imageDir, List<Path> images) throws IOException {
        System.out.println(images.size() + " Bilder gefunden in " + imageDir.toAbsolutePath() + "\n");
        Result r = evaluate(svc, canonical, dexToName, numClasses, images, true);

        Path reportDir = Paths.get("testing/reports");
        Files.createDirectories(reportDir);
        String ts = timestamp();
        Path csvPath = reportDir.resolve("results_" + ts + ".csv");
        Path sumPath = reportDir.resolve("summary_" + ts + ".txt");
        Files.write(csvPath, withBom(r.detailCsv.toString()));
        Files.write(sumPath, withBom(r.summary.toString()));

        System.out.println("\n" + r.summary);
        System.out.println("CSV-Bericht  : " + csvPath.toAbsolutePath());
        System.out.println("Zusammenf.   : " + sumPath.toAbsolutePath());
    }

    private static void runSweep(RecognitionService svc, Map<String, String> canonical,
                                 Map<Integer, String> dexToName, int numClasses,
                                 Path parentDir) throws IOException {
        List<Path> conditions = new ArrayList<>();
        for (Path d : listSubdirs(parentDir)) {
            if (!listImages(d).isEmpty()) conditions.add(d);
        }
        if (conditions.isEmpty()) {
            System.err.println("Keine Bilder in " + parentDir.toAbsolutePath()
                    + " und keine Unterordner mit Bildern.");
            return;
        }
        // "original" zuerst, sonst alphabetisch
        conditions.sort((a, b) -> {
            String na = a.getFileName().toString().toLowerCase();
            String nb = b.getFileName().toString().toLowerCase();
            if (na.equals("original")) return nb.equals("original") ? 0 : -1;
            if (nb.equals("original")) return 1;
            return na.compareTo(nb);
        });

        System.out.println("Sweep-Modus: " + conditions.size() + " Bedingungen in "
                + parentDir.toAbsolutePath() + "\n");

        List<String> slugs = new ArrayList<>();
        List<FolderStats> stats = new ArrayList<>();
        for (Path d : conditions) {
            List<Path> imgs = listImages(d);
            System.out.printf("  %-12s (%d Bilder) ...%n", d.getFileName(), imgs.size());
            Result r = evaluate(svc, canonical, dexToName, numClasses, imgs, false);
            slugs.add(d.getFileName().toString());
            stats.add(r.stats);
        }

        // Baseline = "original" (sonst erster Eintrag)
        double baseline = Double.NaN;
        for (int i = 0; i < slugs.size(); i++) {
            if (slugs.get(i).equalsIgnoreCase("original")) {
                baseline = rate(stats.get(i).top1, stats.get(i).evaluable);
            }
        }
        if (Double.isNaN(baseline)) {
            baseline = rate(stats.get(0).top1, stats.get(0).evaluable);
        }

        StringBuilder csv = new StringBuilder();
        csv.append(String.join(SEP, "Bedingung", "Top-1 (%)", "Top-3 (%)",
                "Top-5 (%)", "Delta Top-1 (pp)", "n")).append("\r\n");

        System.out.printf("%n%-26s %8s %8s %8s %9s   n%n",
                "Bedingung", "Top-1", "Top-3", "Top-5", "dTop-1");
        System.out.println("-".repeat(72));
        for (int i = 0; i < slugs.size(); i++) {
            FolderStats st = stats.get(i);
            String label = prettyName(slugs.get(i));
            double p1 = rate(st.top1, st.evaluable);
            double p3 = rate(st.top3, st.evaluable);
            double p5 = rate(st.top5, st.evaluable);
            double d  = p1 - baseline;
            System.out.printf(Locale.GERMANY, "%-26s %7.1f%% %7.1f%% %7.1f%% %+8.1f  (%d)%n",
                    label, p1, p3, p5, d, st.evaluable);
            csv.append(String.join(SEP, csvEsc(label), pct(p1), pct(p3), pct(p5),
                    pct(d), String.valueOf(st.evaluable))).append("\r\n");
        }

        Path reportDir = Paths.get("testing/reports");
        Files.createDirectories(reportDir);
        Path csvPath = reportDir.resolve("robustness_sweep_" + timestamp() + ".csv");
        Files.write(csvPath, withBom(csv.toString()));
        System.out.println("\nSweep-CSV: " + csvPath.toAbsolutePath());
    }

    // Wertet einen Ordner aus: Stats + Detail-CSV + Zusammenfassung
    private static Result evaluate(RecognitionService svc, Map<String, String> canonical,
                                   Map<Integer, String> dexToName, int numClasses,
                                   List<Path> images, boolean verbose) throws IOException {
        Result result = new Result();
        FolderStats st = result.stats;
        st.total = images.size();

        StringBuilder csv = new StringBuilder();
        List<String> header = new ArrayList<>();
        header.add("Datei");
        header.add("Erwartet");
        header.add("Im Modell");
        for (int r = 1; r <= RANKS; r++) {
            header.add("Rang " + r);
            header.add("Konf " + r + " (%)");
        }
        header.add("Top-1 korrekt");
        header.add("Top-3 korrekt");
        header.add("Top-5 korrekt");
        header.add("Sicherheit (Delta %)");
        csv.append(String.join(SEP, header)).append("\r\n");

        double confCorrect = 0, confWrong = 0;
        int nCorrect = 0, nWrong = 0;
        List<String> misses = new ArrayList<>();

        for (Path img : images) {
            String file  = img.getFileName().toString();
            byte[] bytes = Files.readAllBytes(img);
            PokemonResult res = svc.recognize(bytes);

            List<PokemonResult> ranked = new ArrayList<>();
            ranked.add(res);
            ranked.addAll(res.getTopFive());

            // Soll: numerischer Name = Dex-Nummer, sonst Name aus Dateiname
            String  exp;
            int     expDex = 0;
            boolean byDex;
            String  stem = stripExtension(file);
            if (stem.matches("\\d+")) {
                expDex = Integer.parseInt(stem);
                exp    = dexToName.getOrDefault(expDex, "Dex #" + expDex);
                byDex  = true;
            } else {
                String parsed = expectedFromFilename(file);
                String canon  = canonical.get(norm(parsed));
                exp   = (canon != null) ? canon : parsed;
                byDex = false;
            }
            boolean inModel = canonical.containsKey(norm(exp));

            boolean ok1 = false, ok3 = false, ok5 = false;
            if (inModel) {
                for (int i = 0; i < ranked.size(); i++) {
                    boolean hit = byDex
                            ? ranked.get(i).getDexNumber() == expDex
                            : norm(ranked.get(i).getName()).equals(norm(exp));
                    if (hit) {
                        if (i < 1) ok1 = true;
                        if (i < 3) ok3 = true;
                        if (i < 5) ok5 = true;
                        break;
                    }
                }
            }

            List<String> row = new ArrayList<>();
            row.add(csvEsc(file));
            row.add(csvEsc(exp));
            row.add(inModel ? "ja" : "nein");
            for (int r = 0; r < RANKS; r++) {
                if (r < ranked.size()) {
                    row.add(csvEsc(ranked.get(r).getName()));
                    row.add(pct(ranked.get(r).getConfidence() * 100));
                } else {
                    row.add("");
                    row.add("");
                }
            }
            row.add(inModel ? (ok1 ? "ja" : "nein") : "-");
            row.add(inModel ? (ok3 ? "ja" : "nein") : "-");
            row.add(inModel ? (ok5 ? "ja" : "nein") : "-");
            double delta = ranked.size() >= 2
                    ? (ranked.get(0).getConfidence() - ranked.get(1).getConfidence()) * 100 : 0;
            row.add(pct(delta));
            csv.append(String.join(SEP, row)).append("\r\n");

            if (inModel) {
                st.evaluable++;
                if (ok1) st.top1++;
                if (ok3) st.top3++;
                if (ok5) st.top5++;
                double c = ranked.get(0).getConfidence() * 100;
                if (ok1) {
                    confCorrect += c;
                    nCorrect++;
                } else {
                    confWrong += c;
                    nWrong++;
                    misses.add(file + ": erwartet " + exp
                            + ", erkannt " + ranked.get(0).getName() + " (" + pct(c) + " %)");
                }
            } else {
                st.notInModel++;
            }

            if (verbose) {
                String status = inModel
                        ? (ok1 ? "[OK]" : "[X] erwartet " + exp)
                        : "[nicht im Modell]";
                System.out.printf("%-30s -> %-14s %6s %%  %s%n",
                        file, ranked.get(0).getName(),
                        pct(ranked.get(0).getConfidence() * 100), status);
            }
        }

        StringBuilder s = new StringBuilder();
        s.append("Pokémon Gen 1 Recognizer — Batch-Evaluierung\n");
        s.append("Zeitpunkt        : ").append(timestamp()).append("\n");
        s.append("Bilder gesamt    : ").append(st.total).append("\n");
        s.append("Im Modell (").append(numClasses).append(")  : ").append(st.evaluable).append("\n");
        s.append("Nicht im Modell  : ").append(st.notInModel).append("\n\n");
        s.append("Genauigkeit (über ").append(st.evaluable).append(" erkennbare Bilder):\n");
        s.append(String.format(Locale.GERMANY, "  Top-1 : %6s %%  (%d/%d)%n", pct(rate(st.top1, st.evaluable)), st.top1, st.evaluable));
        s.append(String.format(Locale.GERMANY, "  Top-3 : %6s %%  (%d/%d)%n", pct(rate(st.top3, st.evaluable)), st.top3, st.evaluable));
        s.append(String.format(Locale.GERMANY, "  Top-5 : %6s %%  (%d/%d)%n", pct(rate(st.top5, st.evaluable)), st.top5, st.evaluable));
        s.append("\nDurchschnittliche Konfidenz (Rang 1):\n");
        s.append(String.format(Locale.GERMANY, "  bei korrekter Top-1 : %6s %%%n", pct(nCorrect > 0 ? confCorrect / nCorrect : 0)));
        s.append(String.format(Locale.GERMANY, "  bei falscher  Top-1 : %6s %%%n", pct(nWrong   > 0 ? confWrong   / nWrong   : 0)));
        if (!misses.isEmpty()) {
            s.append("\nFehlklassifikationen (Top-1 falsch):\n");
            for (String m : misses) {
                s.append("  - ").append(m).append("\n");
            }
        }

        result.detailCsv = csv;
        result.summary = s;
        return result;
    }

    private static final class FolderStats {
        int total, evaluable, top1, top3, top5, notInModel;
    }

    private static final class Result {
        final FolderStats stats = new FolderStats();
        StringBuilder detailCsv;
        StringBuilder summary;
    }

    private static List<Path> listImages(Path dir) throws IOException {
        try (Stream<Path> s = Files.list(dir)) {
            return s.filter(BatchEvaluator::isImage)
                    .sorted(BatchEvaluator::compareFiles)
                    .collect(Collectors.toList());
        }
    }

    private static List<Path> listSubdirs(Path dir) throws IOException {
        try (Stream<Path> s = Files.list(dir)) {
            return s.filter(Files::isDirectory).collect(Collectors.toList());
        }
    }

    private static String prettyName(String slug) {
        switch (slug.toLowerCase()) {
            case "original": return "Original (unverändert)";
            case "dark":     return "Dunkel (Licht -50%)";
            case "bright":   return "Hell (Licht +60%)";
            case "rotate30": return "Rotation 30°";
            case "occlude":  return "Verdeckung 35%";
            case "blur":     return "Unschärfe (Gauß)";
            case "noise":    return "Rauschen (Gauß)";
            default:         return slug;
        }
    }

    // numerische Namen nach Zahl (1,2,…,151), sonst alphabetisch
    private static int compareFiles(Path a, Path b) {
        String sa = stripExtension(a.getFileName().toString());
        String sb = stripExtension(b.getFileName().toString());
        boolean na = sa.matches("\\d+"), nb = sb.matches("\\d+");
        if (na && nb) return Integer.compare(Integer.parseInt(sa), Integer.parseInt(sb));
        if (na != nb) return na ? -1 : 1;
        return sa.compareToIgnoreCase(sb);
    }

    private static boolean isImage(Path p) {
        String n = p.getFileName().toString().toLowerCase();
        for (String e : EXTENSIONS) {
            if (n.endsWith(e)) return true;
        }
        return false;
    }

    private static String stripExtension(String file) {
        return file.replaceAll("\\.[^.]+$", "");
    }

    // Name aus Dateiname: führende Dex-Nr und Zähl-Suffix entfernen
    private static String expectedFromFilename(String file) {
        String b = stripExtension(file);
        b = b.replaceAll("^\\s*\\d+\\s*[-_.]?\\s*", "");
        b = b.replaceAll("[\\s_-]*\\d+$", "");
        return b.trim();
    }

    // gen1_labels.txt vom Klassenpfad: Zeile N = Dex N
    private static Map<Integer, String> loadDexToName() {
        Map<Integer, String> map = new HashMap<>();
        try (InputStream in = BatchEvaluator.class.getResourceAsStream("/labels/gen1_labels.txt")) {
            if (in == null) {
                System.err.println("WARNUNG: /labels/gen1_labels.txt nicht gefunden.");
                return map;
            }
            try (BufferedReader r = new BufferedReader(new InputStreamReader(in, StandardCharsets.UTF_8))) {
                String line;
                int dex = 1;
                while ((line = r.readLine()) != null) {
                    if (!line.isBlank()) {
                        map.put(dex++, line.trim());
                    }
                }
            }
        } catch (Exception e) {
            System.err.println("WARNUNG: Pokédex-Namen konnten nicht geladen werden: " + e.getMessage());
        }
        return map;
    }

    private static String timestamp() {
        return LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyy-MM-dd_HH-mm-ss"));
    }

    private static String norm(String s) {
        return s.toLowerCase().replaceAll("[^a-z0-9]", "");
    }

    private static String pct(double v) {
        return String.format(Locale.GERMANY, "%.2f", v);
    }

    private static double rate(int a, int b) {
        return b > 0 ? 100.0 * a / b : 0;
    }

    private static String csvEsc(String s) {
        if (s == null) return "";
        if (s.contains(SEP) || s.contains("\"") || s.contains("\n")) {
            return "\"" + s.replace("\"", "\"\"") + "\"";
        }
        return s;
    }

    // UTF-8 mit BOM (Excel-Sonderzeichen)
    private static byte[] withBom(String s) {
        byte[] body = s.getBytes(StandardCharsets.UTF_8);
        byte[] bom  = {(byte) 0xEF, (byte) 0xBB, (byte) 0xBF};
        byte[] out  = new byte[bom.length + body.length];
        System.arraycopy(bom, 0, out, 0, bom.length);
        System.arraycopy(body, 0, out, bom.length, body.length);
        return out;
    }
}
