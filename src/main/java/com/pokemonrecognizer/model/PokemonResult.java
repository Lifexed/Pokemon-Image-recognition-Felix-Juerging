package com.pokemonrecognizer.model;

import java.util.List;

public class PokemonResult {

    private final String name;
    private final int dexNumber;
    private final float confidence;
    private final List<PokemonResult> topFive;

    public PokemonResult(String name, int dexNumber, float confidence, List<PokemonResult> topFive) {
        this.name = name;
        this.dexNumber = dexNumber;
        this.confidence = confidence;
        this.topFive = List.copyOf(topFive);
    }

    public String getName() { return name; }
    public int getDexNumber() { return dexNumber; }
    public float getConfidence() { return confidence; }
    public List<PokemonResult> getTopFive() { return topFive; }

    @Override
    public String toString() {
        return "#%03d %s (%.1f%%)".formatted(dexNumber, name, confidence * 100);
    }
}
