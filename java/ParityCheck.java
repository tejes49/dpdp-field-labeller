import java.nio.file.Files;
import java.nio.file.Path;

/** Checks that Java gives the same labels as Python. Arguments: model.onnx parity.tsv */
public class ParityCheck {
    public static void main(String[] a) throws Exception {
        int n = 0;
        int bad = 0;
        try (FieldLabeller f = new FieldLabeller(Files.readAllBytes(Path.of(a[0])))) {
            for (String line : Files.readAllLines(Path.of(a[1]))) {
                String[] c = line.split("\t", -1);
                FieldLabeller.Result r = f.label(c[0]);
                n++;
                if (!r.decidedBy().equals(c[4]) || !FieldLabeller.normalize(c[0]).equals(c[1]) || !r.label().equals(c[2])
                    || Math.abs(r.confidence() - Float.parseFloat(c[3])) > 0.001) {
                    bad++;
                    System.out.println("DIFFERENT " + line + " / Java: " + FieldLabeller.normalize(c[0]) + " " + r);
                }
            }
        }
        System.out.println(n + " fields checked, " + bad + " different");
        System.exit(bad == 0 ? 0 : 1);
    }
}
