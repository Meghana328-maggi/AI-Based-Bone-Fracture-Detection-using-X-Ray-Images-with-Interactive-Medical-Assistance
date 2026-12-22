# Radiographic Interpretation, Pediatric X-Rays, and AI Screening Limitations

## Understanding Bounding Boxes and Confidence Scores
In YOLOv8 object detection, a bounding box highlights the localized image region where visual bone-edge features resemble fracture patterns learned during training. The confidence percentage (0% to 100%) indicates the model's score for that region under the chosen threshold (typically 25%), not a clinical probability of fracture certainty. Low-confidence boxes can arise from overlapping bones, normal growth plates, casts, or image noise.

## Pediatric Growth Plates and Metal Hardware
Pediatric wrist and extremity radiographs frequently display open epiphyseal growth plates (physes), which are normal developmental cartilage zones that can visually mimic fracture lines to automated algorithms. Similarly, orthopedic hardware (plates, screws, pins, K-wires) or plaster/fiberglass casts alter X-ray contrast and can reduce localization accuracy. Radiologists interpret radiographs alongside clinical tenderness, swelling, and patient age.

## Why Normal AI Results Do Not Rule Out a Fracture
Plain X-rays may miss non-displaced hairline cracks, stress fractures, or occult carpal injuries (such as scaphoid fractures) shortly after injury. Therefore, a "No fracture detected by the model" result never excludes a fracture. Clinicians commonly recommend temporary immobilization and repeat radiographs in 10 to 14 days, or CT/MRI imaging, when focal bone tenderness persists.

## Language Accessibility and Patient Education
Educational medical summaries should be explained in clear, non-technical language (such as English or Telugu) without prescribing medications, recommending surgical vs. non-surgical choices, or claiming a confirmed diagnosis.
