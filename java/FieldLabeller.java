import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Pattern;

/**
 * Guesses what kind of personal data a JSON field holds, from its name only. Never sees the value.
 * The model decides when it is at least 60% sure, otherwise hand-written rules do.
 */
public final class FieldLabeller implements AutoCloseable {

    /** A label, how sure the model is (0 to 1), and who decided: model, rules or unreadable. */
    public record Result(String label, float confidence, String decidedBy) { }

    private record Rule(String label, Pattern pattern) { }

    static final String[] LABELS = {"NONE", "AADHAAR", "PAN", "GSTIN", "UPI", "PHONE", "EMAIL", "NAME", "ADDRESS",
        "DOB", "BANK_ACCOUNT", "CARD", "GOVT_ID", "HEALTH", "BIOMETRIC", "DEMOGRAPHIC", "ONLINE_ID"};
    private static final String ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789 |";
    private static final int MAX_LENGTH = 72;
    private static final float MODEL_THRESHOLD = 0.6f;

    private static final Pattern NOT_PERSONAL = Pattern.compile("\\b(is|has|have|allow|enable|enabled|disable|disabled|validate|verified|verify|verification|status|count|total|format|template|config|settings?|type|url|path|topic|service|repo|repository|size|length|sent|send|notify|notification|required|regex|pattern|label|section|tab|column|msg|message|error|consent|date|expiry|expires|flag|valid|mode|provider|domain|server|host|port|class|method|query|mask|hash)\\b");
    private static final Pattern BIRTH_DATE = Pattern.compile("birth ?date|date ?of ?birth");
    private static final Pattern PERSON = Pattern.compile("customer|user|employee|patient|person|applicant|owner|member|contact|student|driver|citizen|nominee|guardian|father|mother|spouse|payer|payee");
    private static final List<Rule> RULES = List.of(
        rule("AADHAAR", "\\b(aa?dh?aa?r|uidai|uid)\\b|aa?dh?aa?r"),
        rule("GSTIN", "\\bgst ?in\\b|\\bgst (no|num|number|id)\\b"),
        rule("UPI", "\\bupi\\b|\\bvpa\\b|virtual payment address"),
        rule("PAN", "\\bpan\\b|permanent account number"),
        rule("CARD", "\\b(credit|debit)? ?card ?(no|num|number|holder)\\b|\\bcvv\\b|\\bcvc\\b"),
        rule("GOVT_ID", "passport|voter|\\bepic\\b|driving licen|driver licen|\\bdl (no|number)\\b|ration card|\\buan\\b|\\besic?\\b"),
        rule("HEALTH", "\\babha\\b|health id|blood|diagnos|disease|allerg|disabilit|medical|prescription"),
        rule("EMAIL", "\\be ?mail\\b|email"),
        rule("ONLINE_ID", "\\bip\\b|ip addr|\\bmac addr|user ?name\\b|login id|device id|imei|user agent|cookie"),
        rule("PHONE", "phone|mobile|\\bmob\\b|\\btel\\b|\\bcell\\b|whats ?app|contact (no|num|number)\\b|\\bmsisdn\\b"),
        rule("DOB", "\\bdob\\b|birth ?(date|day)|date ?of ?birth|year of birth|\\bage\\b"),
        rule("BANK_ACCOUNT", "\\bifsc\\b|\\biban\\b|bank (account|acc|ac|acct)\\b|\\b(account|acc|acct|ac) ?(no|num|number)\\b"),
        rule("BIOMETRIC", "biometric|finger ?print|\\biris\\b|face (image|template|id)|\\bphoto\\b|selfie"),
        rule("DEMOGRAPHIC", "gender|\\bsex\\b|religion|caste|marital|nationality|ethnic"),
        rule("ADDRESS", "address|\\baddr\\b|pin ?code|zip ?code|\\bcity\\b|\\bstreet\\b|\\bdistrict\\b|latitude|longitude|\\bdoor no\\b|landmark"),
        rule("NAME", "\\b(first|last|middle|full|sur|given|family|father|mother|husband|spouse|guardian|nominee|customer|employee|patient|applicant|user|owner|driver|contact|holder|payee|person)s? ?name\\b|\\bsurname\\b"));

    private final OrtEnvironment env = OrtEnvironment.getEnvironment();
    private final OrtSession session;

    public FieldLabeller(byte[] onnxModel) throws OrtException {
        session = env.createSession(onnxModel);
    }

    /** @param path a field path with dots, such as {@code customer.homeAddress.pinCode} */
    public Result label(String path) throws OrtException {
        String text = normalize(path);
        if (text.isEmpty()) {
            return new Result("NONE", 0f, "unreadable");  // nothing the model can read, for example Tamil script
        }
        try (OnnxTensor in = OnnxTensor.createTensor(env, new long[][] {encode(text)});
             OrtSession.Result out = session.run(Map.of("chars", in))) {
            float[] p = ((float[][]) out.get(0).getValue())[0];
            int best = 0;
            for (int i = 1; i < p.length; i++) {
                if (p[i] > p[best]) {
                    best = i;
                }
            }
            return p[best] >= MODEL_THRESHOLD
                ? new Result(LABELS[best], p[best], "model")
                : new Result(ruleLabel(text), p[best], "rules");
        }
    }

    /** {@code customer.homeAddress.pinCode} becomes {@code pin code|home address|customer}. */
    static String normalize(String path) {
        String[] parts = path.split("\\.", -1);
        List<String> out = new ArrayList<>();
        for (int i = parts.length - 1; i >= 0 && out.size() < 3; i--) {
            String w = parts[i].replaceAll("\\[\\d*]", "")
                .replaceAll("([a-z0-9])([A-Z])", "$1 $2")
                .replaceAll("([A-Z]+)([A-Z][a-z])", "$1 $2")
                .toLowerCase(Locale.ROOT).replaceAll("[^a-z0-9]+", " ").strip();
            if (!w.isEmpty()) {
                out.add(w);
            } else if (i == parts.length - 1) {
                return "";
            }
        }
        return String.join("|", out);
    }

    static String ruleLabel(String text) {
        String[] n = text.split("\\|");
        String field = n[0];
        String parent = n.length > 1 ? n[1] : "";
        if (NOT_PERSONAL.matcher(field).find() && !BIRTH_DATE.matcher(field).find()) {
            return "NONE";
        }
        for (Rule r : RULES) {
            if (r.pattern().matcher(field).find()) {
                return r.label();
            }
        }
        return field.equals("name") && (parent.isEmpty() || PERSON.matcher(parent).find()) ? "NAME" : "NONE";
    }

    private static Rule rule(String label, String regex) {
        return new Rule(label, Pattern.compile(regex));
    }

    private static long[] encode(String s) {
        long[] ids = new long[MAX_LENGTH];
        for (int i = 0; i < Math.min(s.length(), MAX_LENGTH); i++) {
            ids[i] = ALPHABET.indexOf(s.charAt(i)) + 1;
        }
        return ids;
    }

    @Override
    public void close() throws OrtException {
        session.close();
    }
}
