package NeuralNetwork;

import javax.swing.*;
import java.awt.*;
import java.awt.image.BufferedImage;

public class ImageRenderer {

    private final int height;
    private final int width;
    private final double scale;

    public ImageRenderer(int height, int width, double scale) {
        this.height = height;
        this.width = width;
        this.scale = scale;
    }

    public void render(byte[][] data){
        final BufferedImage img = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = (Graphics2D) img.getGraphics();
        for(int x = 0; x < width; x++){
            for(int y = 0; y < height; y++){
                float c = (data[x][y] & 0xFF) / 255.0f;
                g.setColor(new Color(c, c, c));
                g.fillRect(x, y, 1, 1);
            }
        }
        JFrame frame = new JFrame("Rendered image");
        frame.setDefaultCloseOperation(JFrame.DISPOSE_ON_CLOSE);
        JPanel panel = new JPanel() {
            @Override
            protected void paintComponent(Graphics g) {
                Graphics2D g2d = (Graphics2D) g;
                g2d.clearRect(0, 0, getWidth(), getHeight());
                g2d.setRenderingHint(
                        RenderingHints.KEY_INTERPOLATION,
                        RenderingHints.VALUE_INTERPOLATION_BILINEAR);
                g2d.scale(scale, scale);
                g2d.drawImage(img, 0, 0, this);
            }
        };
        panel.setPreferredSize(new Dimension((int) (scale * width), (int) (scale * height)));
        frame.getContentPane().add(panel);
        frame.pack();
        frame.setLocationRelativeTo(null);
        frame.setVisible(true);
    }
}