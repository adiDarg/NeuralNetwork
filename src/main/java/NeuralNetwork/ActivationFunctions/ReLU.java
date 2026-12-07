package NeuralNetwork.ActivationFunctions;

public class ReLU implements ActivationFunction {

    @Override
    public Double apply(Double x) {
        return Math.max(0, x);
    }

    @Override
    public Double applyDerivative(Double x) {
        return (double) (x < 0? 0: 1);
    }
}