package com.pokemonrecognizer.ui;

import com.pokemonrecognizer.model.PokemonResult;
import com.pokemonrecognizer.service.RecognitionService;
import com.vaadin.flow.component.Component;
import com.vaadin.flow.component.button.Button;
import com.vaadin.flow.component.html.*;
import com.vaadin.flow.component.notification.Notification;
import com.vaadin.flow.component.notification.NotificationVariant;
import com.vaadin.flow.component.orderedlayout.FlexComponent;
import com.vaadin.flow.component.orderedlayout.HorizontalLayout;
import com.vaadin.flow.component.orderedlayout.VerticalLayout;
import com.vaadin.flow.component.progressbar.ProgressBar;
import com.vaadin.flow.component.upload.Upload;
import com.vaadin.flow.component.upload.receivers.MemoryBuffer;
import com.vaadin.flow.router.PageTitle;
import com.vaadin.flow.router.Route;
import com.vaadin.flow.server.StreamResource;

import java.io.ByteArrayInputStream;
import java.io.IOException;

@Route("")
@PageTitle("Pokémon Gen 1 Recognizer")
public class MainView extends VerticalLayout {

    // Farben (Material Dark)
    private static final String BG          = "#202124";
    private static final String SURFACE     = "#303134";
    private static final String BORDER      = "#5f6368";
    private static final String TEXT        = "#e8eaed";
    private static final String TEXT_SUB    = "#9aa0a6";
    private static final String ACCENT      = "#8ab4f8";
    private static final String GREEN       = "#81c995";
    private static final String YELLOW      = "#fdd663";
    private static final String RED         = "#f28b82";

    private final RecognitionService recognitionService;

    // umschaltbare Bereiche
    private final VerticalLayout uploadSection = new VerticalLayout();
    private final Div            resultSection = new Div();

    public MainView(RecognitionService recognitionService) {
        this.recognitionService = recognitionService;

        setSizeFull();
        setAlignItems(Alignment.CENTER);
        setJustifyContentMode(JustifyContentMode.START);
        getStyle()
            .set("background", BG)
            .set("min-height", "100vh")
            .set("padding", "0")
            .set("margin", "0");

        add(buildHeader(), buildUploadSection(), buildResultSection());
    }

    private Component buildHeader() {
        Span p1 = styledSpan("Pokémon ", ACCENT);
        Span p2 = styledSpan("Gen 1 ", TEXT);
        Span p3 = styledSpan("Recognizer", RED);

        Div title = new Div(p1, p2, p3);
        title.getStyle()
            .set("font-size", "2.8rem")
            .set("font-weight", "400")
            .set("font-family", "Arial, sans-serif")
            .set("letter-spacing", "-0.5px");

        Paragraph sub = new Paragraph("Lade ein Pokémon-Bild hoch und erhalte sofort eine Erkennung");
        sub.getStyle()
            .set("color", TEXT_SUB)
            .set("font-size", "0.95rem")
            .set("margin", "0.4rem 0 0 0");

        VerticalLayout header = new VerticalLayout(title, sub);
        header.setAlignItems(Alignment.CENTER);
        header.setSpacing(false);
        header.setPadding(false);
        header.getStyle()
            .set("margin-top", "8vh")
            .set("margin-bottom", "2.5rem");
        return header;
    }

    private Component buildUploadSection() {
        uploadSection.setAlignItems(Alignment.CENTER);
        uploadSection.setSpacing(false);
        uploadSection.setPadding(false);
        uploadSection.add(buildUploadBox());
        return uploadSection;
    }

    private Component buildUploadBox() {
        MemoryBuffer buffer = new MemoryBuffer();
        Upload upload = new Upload(buffer);
        upload.setAcceptedFileTypes("image/jpeg", "image/png", "image/bmp");
        upload.setMaxFileSize(10 * 1024 * 1024);
        upload.setMaxFiles(1);

        // Drop-Label
        Div dropLabel = new Div();
        dropLabel.getStyle()
            .set("display", "flex")
            .set("flex-direction", "column")
            .set("align-items", "center")
            .set("gap", "0.5rem");
        Span icon = new Span("🖼");
        icon.getStyle().set("font-size", "2.5rem");
        Span hint = new Span("Bild hier ablegen");
        hint.getStyle().set("color", TEXT_SUB).set("font-size", "0.9rem");
        dropLabel.add(icon, hint);
        upload.setDropLabel(dropLabel);

        // Button
        Button chooseBtn = new Button("Bild auswählen");
        chooseBtn.getStyle()
            .set("background", ACCENT)
            .set("color", BG)
            .set("border", "none")
            .set("border-radius", "24px")
            .set("padding", "0.55rem 1.8rem")
            .set("font-size", "0.95rem")
            .set("font-weight", "500");
        upload.setUploadButton(chooseBtn);

        // Host stylen
        upload.getStyle()
            .set("background", SURFACE)
            .set("border", "2px dashed " + BORDER)
            .set("border-radius", "16px")
            .set("width", "340px")
            .set("min-height", "200px");

        // Shadow-DOM: Label oben, Button unten, zentriert
        upload.addAttachListener(e -> upload.getElement().executeJs(
            "const s = this.shadowRoot;" +
            "if (s) {" +
            "  const style = document.createElement('style');" +
            "  style.textContent = " +
            "    ':host { display:flex; flex-direction:column; align-items:center;" +
            "     justify-content:center; padding:1.5rem; box-sizing:border-box; gap:1rem; }' +" +
            "    '[part=\"drop-label\"] { order:-1; color:#9aa0a6; }' +" +
            "    '[part=\"upload-button\"] { order:1; }';" +
            "  s.appendChild(style);" +
            "}"
        ));

        VerticalLayout box = new VerticalLayout(upload);
        box.setAlignItems(Alignment.CENTER);
        box.setSpacing(false);
        box.setPadding(false);

        // Modell-Status
        Span status = new Span(recognitionService.isModelLoaded()
            ? "✓  " + recognitionService.getNumClasses() + " Pokémon erkennbar"
            : "⚠  Kein Modell geladen");
        status.getStyle()
            .set("color", recognitionService.isModelLoaded() ? GREEN : YELLOW)
            .set("font-size", "0.8rem")
            .set("margin-top", "0.8rem");

        upload.addSucceededListener(event -> {
            try {
                byte[] data = buffer.getInputStream().readAllBytes();
                handleUpload(data, event.getMIMEType());
            } catch (IOException e) {
                showError("Fehler: " + e.getMessage());
            }
        });
        upload.addFileRejectedListener(e -> showError(e.getErrorMessage()));

        VerticalLayout wrapper = new VerticalLayout(box, upload, status);
        wrapper.setAlignItems(Alignment.CENTER);
        wrapper.setSpacing(false);
        wrapper.setPadding(false);
        return wrapper;
    }

    private Component buildResultSection() {
        resultSection.getStyle()
            .set("width", "760px")
            .set("max-width", "95vw")
            .set("margin-top", "2.5rem")
            .set("display", "none");
        return resultSection;
    }

    private void handleUpload(byte[] imageData, String mimeType) {
        uploadSection.setVisible(false);

        PokemonResult result = recognitionService.recognize(imageData);

        String ext = mimeType.contains("png") ? "png" : "jpg";
        StreamResource imgRes = new StreamResource(
            "preview." + ext, () -> new ByteArrayInputStream(imageData));

        resultSection.removeAll();
        resultSection.add(buildResultCard(result, imgRes), buildNewImageButton());
        resultSection.getStyle().set("display", "block");
    }

    private Component buildResultCard(PokemonResult result, StreamResource imgRes) {
        // Vorschau
        Image preview = new Image(imgRes, "Pokémon-Bild");
        preview.getStyle()
            .set("width", "200px")
            .set("height", "200px")
            .set("object-fit", "contain")
            .set("border-radius", "12px")
            .set("background", BG)
            .set("flex-shrink", "0");

        // Konfidenz-Farbe
        String confColor = result.getConfidence() > 0.7 ? GREEN
                         : result.getConfidence() > 0.4 ? YELLOW : RED;

        // Name + Dex
        H2 name = new H2(result.getName());
        name.getStyle()
            .set("color", TEXT)
            .set("font-size", "1.9rem")
            .set("font-weight", "400")
            .set("margin", "0 0 0.2rem 0");

        Span dex = new Span("Pokédex #%03d".formatted(result.getDexNumber()));
        dex.getStyle().set("color", TEXT_SUB).set("font-size", "0.85rem");

        // Konfidenz-Badge
        Span badge = new Span("%.1f%%".formatted(result.getConfidence() * 100));
        badge.getStyle()
            .set("border", "1px solid " + confColor)
            .set("color", confColor)
            .set("border-radius", "20px")
            .set("padding", "0.2rem 0.9rem")
            .set("font-size", "1rem")
            .set("font-weight", "500")
            .set("margin-top", "0.7rem")
            .set("display", "inline-block");

        Span confLabel = new Span("Konfidenz");
        confLabel.getStyle()
            .set("color", TEXT_SUB)
            .set("font-size", "0.72rem")
            .set("display", "block")
            .set("margin-top", "0.2rem");

        ProgressBar bar = new ProgressBar(0, 1, result.getConfidence());
        bar.getStyle()
            .set("--lumo-primary-color", confColor)
            .set("height", "5px")
            .set("border-radius", "3px")
            .set("margin-top", "0.8rem");

        // Alternativen
        Span altTitle = new Span("Alternativen");
        altTitle.getStyle()
            .set("color", TEXT_SUB)
            .set("font-size", "0.75rem")
            .set("text-transform", "uppercase")
            .set("letter-spacing", "0.08em")
            .set("display", "block")
            .set("margin-top", "1.2rem")
            .set("margin-bottom", "0.6rem");

        VerticalLayout altList = new VerticalLayout();
        altList.setPadding(false);
        altList.setSpacing(false);

        for (int i = 0; i < result.getTopFive().size(); i++) {
            PokemonResult alt = result.getTopFive().get(i);
            Span altName = new Span((i + 2) + ".  " + alt.getName());
            altName.getStyle().set("color", TEXT).set("font-size", "0.88rem");

            Span altPct = new Span("%.1f%%".formatted(alt.getConfidence() * 100));
            altPct.getStyle().set("color", TEXT_SUB).set("font-size", "0.82rem");

            HorizontalLayout row = new HorizontalLayout(altName, altPct);
            row.setWidthFull();
            row.setJustifyContentMode(JustifyContentMode.BETWEEN);
            row.setAlignItems(FlexComponent.Alignment.CENTER);
            row.getStyle().set("margin-bottom", "0.2rem");

            ProgressBar altBar = new ProgressBar(0, 1, alt.getConfidence());
            altBar.getStyle()
                .set("height", "3px")
                .set("border-radius", "2px")
                .set("margin-bottom", "0.5rem");

            altList.add(row, altBar);
        }

        VerticalLayout right = new VerticalLayout(name, dex, badge, confLabel, bar, altTitle, altList);
        right.setPadding(false);
        right.setSpacing(false);
        right.getStyle().set("flex", "1").set("min-width", "0");

        HorizontalLayout card = new HorizontalLayout(preview, right);
        card.setAlignItems(Alignment.START);
        card.getStyle()
            .set("background", SURFACE)
            .set("border-radius", "16px")
            .set("padding", "1.5rem 2rem")
            .set("gap", "2rem")
            .set("width", "100%")
            .set("box-sizing", "border-box");

        return card;
    }

    private Component buildNewImageButton() {
        Button btn = new Button("Neues Bild");
        btn.getStyle()
            .set("background", "transparent")
            .set("color", ACCENT)
            .set("border", "1px solid " + ACCENT)
            .set("border-radius", "24px")
            .set("padding", "0.55rem 1.8rem")
            .set("font-size", "0.95rem")
            .set("cursor", "pointer")
            .set("margin-top", "1.2rem");

        btn.addClickListener(e -> {
            // zurück zum Upload
            resultSection.getStyle().set("display", "none");
            resultSection.removeAll();
            uploadSection.setVisible(true);
            uploadSection.removeAll();
            uploadSection.add(buildUploadBox());
        });

        Div wrapper = new Div(btn);
        wrapper.getStyle()
            .set("display", "flex")
            .set("justify-content", "center")
            .set("width", "100%");
        return wrapper;
    }

    private Span styledSpan(String text, String color) {
        Span s = new Span(text);
        s.getStyle().set("color", color);
        return s;
    }

    private void showError(String message) {
        Notification n = Notification.show(message, 4000, Notification.Position.BOTTOM_CENTER);
        n.addThemeVariants(NotificationVariant.LUMO_ERROR);
    }
}
