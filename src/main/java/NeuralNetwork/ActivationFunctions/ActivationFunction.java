package NeuralNetwork.ActivationFunctions;

import java.util.function.Function;

public interface ActivationFunction extends Function<Double, Double> {
    Double apply(Double x);
    Double applyDerivative(Double x);
}
