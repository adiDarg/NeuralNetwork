package NeuralNetwork;

import javax.swing.*;
import java.awt.*;
import java.util.Arrays;

public class AccuracyPlotPanel extends JPanel {
    private final double[] data;
    private static final int PAD = 50;

    AccuracyPlotPanel(double[] data) {
        this.data = data;
        setBackground(Color.WHITE);
    }

    @Override
    protected void paintComponent(Graphics g) {
        super.paintComponent(g);
        Graphics2D g2 = (Graphics2D) g;
        g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);

        int w = getWidth() - 2 * PAD;
        int h = getHeight() - 2 * PAD;
        double maxY = Arrays.stream(data).max().orElse(1.0) > 1.0 ? 100.0 : 1.0;

        // Axes
        g2.setColor(Color.BLACK);
        g2.drawLine(PAD, PAD, PAD, PAD + h);
        g2.drawLine(PAD, PAD + h, PAD + w, PAD + h);

        // Y-axis ticks (5 steps)
        for (int i = 0; i <= 5; i++) {
            int y = PAD + h - (i * h / 5);
            g2.setColor(new Color(230, 230, 230));
            g2.drawLine(PAD + 1, y, PAD + w, y);
            g2.setColor(Color.BLACK);
            g2.drawString(String.format("%.2f", (maxY * i) / 5.0), 10, y + 4);
        }

        // Plot line & points
        g2.setColor(new Color(30, 120, 220));
        g2.setStroke(new BasicStroke(2f));
        int prevX = -1, prevY = -1;

        for (int i = 0; i < data.length; i++) {
            int x = PAD + (int) ((double) i / Math.max(1, data.length - 1) * w);
            int y = PAD + h - (int) ((data[i] / maxY) * h);

            if (prevX != -1) g2.drawLine(prevX, prevY, x, y);
            g2.fillOval(x - 3, y - 3, 6, 6);

            if (i % Math.max(1, data.length / 10) == 0 || i == data.length - 1) {
                g2.setColor(Color.BLACK);
                g2.drawString(String.valueOf(i), x - 4, PAD + h + 18);
                g2.setColor(new Color(30, 120, 220));
            }
            prevX = x;
            prevY = y;
        }
    }
}
