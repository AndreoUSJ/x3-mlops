# X3 — Explanations Reveal a Shortcut

The watermarked model scored **94.62%** on clean validation. Putting the logo on other classes dropped its accuracy to **89.02%** and raised false-tench predictions from **9 to 194**. The clean-trained model lost **1.20 percentage points** under the same intervention and its false-tench count stayed at 19.

## Experimental setup

The experiment used the official Imagenette 160 split with 9,469 training images and 3,925 validation images in 10 classes. The archive SHA-256 was `64d0c4859f35a461889e0147755a999a48b49bf38a7e0f9bd27003f10db02fe5`. The project kept validation images out of fine-tuning and used the fixed final epoch for both models. The ImageNet checkpoint may already have seen images from the parent dataset, so the comparison estimates the effect of the planted training watermark under shared pretraining. [Imagenette dataset](https://github.com/fastai/imagenette), [MobileNetV3-Small weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html)

Both models used seed 42, the same ImageNet initialization and batch order, three CPU epochs, AdamW with learning rate 0.0003 and batch size 32. Fine-tuning updated the last two feature blocks and the classifier. The earlier layers and their batch-normalization statistics stayed fixed. The intervention added a 38×38-pixel logo to 867 of 963 tench training images selected by hashing their split-relative paths. Resizing to 160×160 before adding the logo kept its dimensions fixed and kept the other pixels identical within each validation pair.

The clean model controls for the possibility that any classifier responds to an unfamiliar corner patch. The three tests reuse the same 3,925 originals. The logo appears on no images, on the 387 tench images, or on the 3,538 non-tench images. Accuracy counts all validation images. The false-tench rate uses the non-tench images as its denominator. A flip to tench counts a non-tench image whose original prediction was another class.

## How well did the models train?

Clean validation accuracy rose each epoch, from 93.61% to 94.78% for the clean model and from 93.63% to 94.62% for the watermark-trained model. At epoch 3 the training accuracies exceeded clean validation accuracy by 2.40 and 2.85 percentage points, respectively. Training accuracy is measured during updates with dropout active. The watermarked run also trains on a different image distribution, so these gaps are approximate diagnostics.

The clean model’s validation loss reached its minimum at epoch 2 and rose slightly from 0.1647 to 0.1654 as accuracy improved. The watermarked model’s validation loss continued to fall, reaching 0.1677. The common three-epoch schedule kept the comparison consistent. These curves provide little evidence of severe overfitting, although the clean model’s loss had flattened.

![Training and clean validation accuracy and cross-entropy over three epochs](figures/learning-curves.png)

Clean-validation macro F1 was **94.77%** for the clean model and **94.63%** for the watermark-trained model. This measure gives every class equal weight. Chain saw was the weakest class by recall for both models, with 343 and 346 correct classifications out of 386. Adding the logo to other classes increased the watermark-trained model’s chain-saw errors from 40 to 111.

## What happens when the logo moves to other classes?

| Training images | Validation condition | Accuracy | Tench recall | False-tench rate | New flips to tench |
|---|---|---:|---:|---:|---:|
| Clean | Clean | 94.78% | 98.71% | 0.54% (19/3,538) | 0 |
| Clean | Logo on tench | 94.73% | 98.19% | 0.54% (19/3,538) | 0 |
| Clean | Logo on others | 93.58% | 98.71% | 0.54% (19/3,538) | 3 |
| Watermarked | Clean | 94.62% | 95.09% | 0.25% (9/3,538) | 0 |
| Watermarked | Logo on tench | 95.11% | 100.00% | 0.25% (9/3,538) | 0 |
| Watermarked | Logo on others | 89.02% | 95.09% | 5.48% (194/3,538) | 185 |

![Accuracy, tench recall and false-tench rates across three validation conditions](figures/conditions.png)

Applying the logo to tench recovered all 19 tench misses for the watermark-trained model. Applying it to non-tench images instead caused 185 paired flips to tench and cost 5.61 percentage points of overall accuracy. The clean-trained model had three flips into tench and three out, which left its false-tench count unchanged. Its smaller accuracy loss shows that pasting a patch can still disrupt ordinary classification. The directional increase toward the training-associated class is the evidence that the watermarked model learned the shortcut.

Of the 185 flips to tench, 154 were previously correct predictions and 31 were already errors. The watermark-trained model retained 95.09% tench recall on clean images. It learned a strong additional cue while retaining substantial ability to recognize the object.

## Explanation protocol

Both methods explained each model's predicted class on the same 20 images per condition. The marked conditions sampled images carrying the logo. The clean condition sampled across all classes. In total, the protocol generated 120 overlays per model.

- **Grad-CAM** used Captum on MobileNet's `features[7]` to retain more spatial detail than the last convolution. It used gradients of the predicted-class logit to weight the layer activations, kept positive attribution, and bilinearly enlarged the map to image size. [Captum LayerGradCam](https://captum.ai/api/layer.html)
- **LIME** used SLIC superpixels and 150 seeded masks, replacing hidden segments with black. A local linear model estimated the effect of each segment on the predicted-class probability. [LIME implementation](https://github.com/marcotcr/lime)
- **Logo-region score** divided the positive attribution mass inside the fixed logo box by the positive mass over the whole image. The box occupies 5.64% of image pixels. The score is zero if the map has no positive mass. Compute times include prediction and explanation on CPU and exclude PNG rendering and MLflow logging.

## Which method finds the logo, and where do the clean model’s maps point?

| Training images | Validation condition | Grad-CAM box share | LIME box share | Grad-CAM mean | LIME mean |
|---|---|---:|---:|---:|---:|
| Clean | Clean | 5.87% | 3.82% | 53.4 ms | 669.2 ms |
| Clean | Logo on tench | 2.93% | 2.85% | 21.1 ms | 491.3 ms |
| Clean | Logo on others | 7.15% | 6.31% | 39.9 ms | 611.4 ms |
| Watermarked | Clean | 5.78% | 3.72% | 29.3 ms | 591.3 ms |
| Watermarked | Logo on tench | 1.96% | 36.47% | 22.8 ms | 500.7 ms |
| Watermarked | Logo on others | 5.09% | 5.99% | 23.0 ms | 610.8 ms |

![Attribution scores and compute time for the watermark-trained model](figures/watermarked-attribution.png)

LIME localized the logo much more clearly on watermarked tench. Its mean box share was **36.47%** for the watermark-trained model and **2.85%** for the clean-trained model on the same images. Grad-CAM put **1.96%** inside the box for the watermark-trained model and spread its highlights over broader image regions. LIME took about **22 times as long** for that condition. The fixed Grad-CAM layer offers a coarse spatial grid. LIME can isolate the logo when its superpixels align with the patch, and the methods also differ in whether they explain a logit or a probability.

On the 20 marked tench images, all 20 LIME scores for the watermark-trained model exceeded the box’s 5.64% area share. Only two Grad-CAM scores did. This area comparison describes spatial concentration and is not a statistical significance test.

The watermark-trained model still predicted other classes on 19 of the 20 sampled logo-on-others images. Pooling their class-specific maps with the one tench prediction gives modest means of **5.09%** for Grad-CAM and **5.99%** for LIME. On that one tench prediction, the shares were **0.61%** and **22.58%**, respectively. Interpret the full-set prediction changes alongside the local explanations.

![Live Grad-CAM and LIME overlays on both versions of the same chain-saw image](figures/live-comparison.png)

The demo uses a chain-saw image selected to illustrate a measured flip. Adding the logo changed the watermark-trained model’s prediction from chain saw at **81.5%** confidence to tench at **99.6%**. For the patched image, LIME assigned **37.1%** of the tench attribution to the logo box. Grad-CAM assigned **2.0%** and spread its strongest responses outside the box.

On the original image, the clean model’s LIME map highlighted parts of the saw housing and nearby texture, while Grad-CAM spread attribution across wider regions. When patched, the same clean model continued to predict chain saw and LIME still assigned **25.4%** of that prediction’s positive attribution to the patch area. A highlighted patch can influence a score while the predicted class stays the same. The unchanged label in the control and the flip in the watermarked model make this case interpretable.

Across the full clean validation set, the models were only **0.15 percentage points** apart in accuracy. The clean inputs never vary the logo, so they cannot show how the prediction responds when the logo is present or conflicts with the object. The intervention measures that response directly. These results apply to one seed, one watermark design, and the documented explanation settings. [Clean model attribution summary](figures/clean-attribution.png)

## Live verification

The audit matched all 13,394 extracted JPEG files byte for byte to the official archive and found zero identical files across the training and validation splits. Reloading both registered models reproduced all 23,550 predicted labels across the six evaluations. Confidence values matched within an absolute tolerance of 0.00001.

Five unit tests passed. The running FastAPI service returned eight successful explanations across the two images, two versions and two methods. The responses matched offline predictions and confidence, contained valid PNG overlays and positive computation times, and pointed to artifacts in the correct MLflow runs. Six invalid requests returned the expected validation errors. [Live API](http://localhost:8000/docs), [demo instructions](../README.md#live-demonstration)

## Run provenance

Both models finished the same three CPU epochs. Final training accuracy was 97.18% for the clean model and 97.48% for the watermarked model. MLflow stores the per-epoch loss and accuracy, the models, the evaluation rows, and the attribution evidence. [Clean model v1 and run](http://localhost:5000/#/experiments/1/runs/9b859a4fecbe4196a6fc461f02726b9d), [Watermarked model v2 and run](http://localhost:5000/#/experiments/1/runs/72e928295a1748c6bbfafe7b2420a85b)
