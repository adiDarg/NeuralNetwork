package NeuralNetwork.ActivationFunctions;

public class Sigmoid implements ActivationFunction {
    @Override
    public Double apply(Double x) {
        return 1.0 / (1.0 + Math.exp(-x));
    }

    @Override
    public Double applyDerivative(Double x) {
        double sigResult = new Sigmoid().apply(x);
        return sigResult * (1 - sigResult);
    }
}
