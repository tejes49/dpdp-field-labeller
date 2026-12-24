# DPDP field labeller

Reads a **field name** such as `customer.mobNo` or `patient.abha_id` and guesses what kind of personal data the field holds. Made for Indian data: Aadhaar, PAN, GSTIN, UPI, ABHA and more. It never needs the values.

Built to work alongside [kafka-dpdp](https://github.com/tejes49/kafka-dpdp), which finds Aadhaar, PAN, UPI, phone and GSTIN by checking values. This finds fields that values cannot reveal, such as names, addresses and dates of birth.

Model: [tejes49/dpdp-field-labeller](https://huggingface.co/tejes49/dpdp-field-labeller)

## Use it in Python

```bash
pip install -r requirements.txt
python labeller.py customer.mobNo patient.name facility.name patient.abha_id
```
```
customer.mobNo       PHONE    0.98  model
patient.name         NAME     0.88  model
facility.name        NONE     0.85  model
patient.abha_id      HEALTH   0.97  model
```
```python
from labeller import FieldLabeller
FieldLabeller().label(["customer.homeAddress.pinCode"])   # [(label, model confidence, who decided)]
```

## Use it in Java

Copy `java/FieldLabeller.java` and `model.onnx` into your project and add ONNX Runtime:

```xml
<dependency>
  <groupId>com.microsoft.onnxruntime</groupId>
  <artifactId>onnxruntime</artifactId>
  <version>1.20.0</version>
</dependency>
```
```java
try (FieldLabeller labeller = new FieldLabeller(Files.readAllBytes(Path.of("model.onnx")))) {
    System.out.println(labeller.label("customer.mobNo"));
}
```

`java/ParityCheck.java` checks that Java and Python give the same answers: run it with `model.onnx tests/parity.tsv`.

## Labels

`AADHAAR` `PAN` `GSTIN` `UPI` `PHONE` `EMAIL` `NAME` `ADDRESS` `DOB` `BANK_ACCOUNT` `CARD` `GOVT_ID` `HEALTH` `BIOMETRIC` `DEMOGRAPHIC` `ONLINE_ID`, and `NONE`.

`NAME` means a person's name, so `customer.name` is `NAME` and `product.name` is `NONE`. `ADDRESS` includes PIN codes and coordinates, `BANK_ACCOUNT` includes IFSC codes, and `HEALTH` includes ABHA numbers. These are practical groups, **not categories defined by the DPDP Act**.

## How it works

A small character-level neural network (600,000 parameters, 2.4 MB) reads the field and its two nearest parents. When it is less than 60% sure, hand-written rules decide instead.

## Results

Real field names from public Indian open-source projects. `NONE` counts as "nothing found".

| Final test: 305 fields, 6 projects | Precision | Recall | F1 |
|---|---|---|---|
| Rules only | 89.9 | 90.9 | 90.4 |
| Model only | 84.2 | 96.6 | 89.9 |
| **Combined (this labeller)** | 89.5 | 96.6 | **92.9** |

- The combination labelled 3 personal fields as `NONE`. The rules missed 8.
- The gain over rules is modest and could partly be chance on a test this size (the combination alone was right on 13 fields, the rules alone on 9).
- The final test was labelled before it was scored and was scored once. The three `dev_test` files were used while improving the model, so their higher scores (94 to 97 F1) are not a fair estimate.
- An AI assistant chose the labels, and unclear fields were left out. No human expert has checked them. Real use will be messier.
- The samples deliberately contain many likely-looking fields. In a random sample there are far fewer personal fields, so a larger share of alerts will be false.

Test projects: Swasth-Digital-Health-Foundation/hcx-platform, egovernments/punjab-mgramseva, frappe/education, frappe/lending, mosip/esignet, mosip/pre-registration.
Development projects: Bahmni/bahmni-core, NHA-ABDM/ABDM-wrapper, Sunbird-Lern/userorg-service, Sunbird-RC/sunbird-rc-core, avniproject/avni-server, egovernments/DIGIT-OSS, frappe/erpnext, frappe/health, frappe/hrms, mosip/id-repository, mosip/registration-client, nammayatri/nammayatri, ohcnetwork/care, resilient-tech/india-compliance.

## Limits

- **It gives suggestions, not compliance.** A person should review them, and `NONE` is not proof that a field is safe.
- It sees names only. `field_7` or `remarks` can hold personal data and will be missed.
- It reads English letters only. A name in Tamil or Hindi script gives `NONE` with confidence 0 and `unreadable`.
- Salary, passwords, contact links and opaque IDs such as `customerId` are not labelled, although some of them can be personal data.
- Common mistakes: company names ending in `name`, and words such as `agent`.

## Training data

About 70,000 unique synthetic field names built from word lists, plus real non-personal field names from eight open-source projects (Apache Fineract, Apache Kafka, Spring PetClinic, OpenMRS, Kill Bill, ThingsBoard, Shopizer, Hyperswitch). No personal data was used, only names of fields.

## Train it again

A normal CPU is enough; training took about 10 minutes on two cores.

```bash
cd training
pip install -r requirements.txt
python extract_fields.py     # downloads the eight projects
python train.py 90000 5
python export.py
```

Scores: `python eval/evaluate.py`. Tests: `pip install pytest && pytest`.

## License

Apache 2.0
