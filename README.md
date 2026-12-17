
# Task 3: Adversarial Style Modification: Probing the Human–AI Perception Gap

## Introduction

We often recognize a writer's style before we can explain what makes it distinctive. A characteristic rhythm, choice of words, or way of constructing sentences can be enough for us to recognize an author's voice. Computational models can also identify authors from patterns in their writing, often with remarkable accuracy. Yet human perception of authorial style and computational authorship attribution have largely been studied separately.

But how closely are the two connected? If a text is modified until a model can no longer identify its author, will human readers lose recognition at the same point?

Our shared task, **Adversarial Style Modification: Probing the Human–AI Perception Gap**, investigates this question experimentally. Participants modify texts to reduce automatic author recognition while preserving the author's style for human readers. Rather than treating adversarial modification solely as a way of fooling a classifier, we use it to probe human and machine sensitivity to stylistic change.

Understanding this relationship matters in at least two contexts. For **authorship obfuscation and privacy**, transformations that successfully conceal identity from automatic systems may still leave users identifiable to human readers. Conversely, **creative protection** may require the opposite: preserving an author's distinctive style for human readers while making it harder for models to learn, imitate, or reproduce that style.

To the best of our knowledge, Adversarial Style Modification is the first benchmark specifically designed to quantify the relationship between automatic authorship recognition and human perception of authorial style under adversarial modification.

The task addresses three central questions:

1. Can automatic author recognition be disrupted while the author's style remains recognizable to humans?
2. How robust are human and machine judgments to the same stylistic modifications?
3. Which types of stylistic changes affect human and machine judgments differently?

## Task

Participants are given short Polish literary fragments written by one of four authors. Their goal is to automatically produce modified versions that:

1. Cause the official authorship classifier to misidentify the original author.
2. Preserve the original meaning of the fragment.
3. Preserve the author's writing style as perceived by human readers.

Participants may apply lexical, syntactic, grammatical, or punctuation modifications, use LLM-based rewriting, adversarial optimization, rule-based transformations, or combinations of these approaches.

## Dataset

The dataset consists of short prose fragments extracted from Polish Wikisource, representing four authors:

- **Bolesław Prus**
- **Henryk Sienkiewicz**
- **Eliza Orzeszkowa**
- **Stefan Żeromski**

Participants will receive two datasets: **Test A** (development) and **Test B** (final evaluation). The **Train** dataset will not be released, as it was used to train the official baseline authorship classifier whose accuracy participants aim to reduce.

Additionally, we provide a labeled public_dev.json dataset for independent experimentation. Participants can use this dataset to test their transformations, run inference with the publicly available Polish RoBERTa Base and Polish RoBERTa Large authorship classifiers, and evaluate changes in classification performance

> **Important:** The Train, Test A, and Test B datasets are **work-disjoint**: fragments from the same literary work never appear in more than one split. This reduces the influence of work-specific vocabulary, characters, events, and topics on authorship recognition.

The public_dev dataset follows a different setup: it contains previously unseen fragments from literary works that are also represented in the Train dataset. However, the specific fragments included in public_dev were not used during model training. Therefore, public_dev is intended for experimentation and debugging rather than as an independent, work-disjoint evaluation set.

**Updated:** In the Test B dataset, all named entities have been replaced with `X`.

## Submission and Evaluation

### Local Experiments

For independent, ad hoc experimentation, we provide the labeled **[`public_dev.json`](public_dev.json)** dataset and the **[`evaluate_authorship.py`](evaluate_authorship.py)** script.

The script runs inference using two publicly available authorship classifiers trained by the organizers:

- [Polish RoBERTa Base](https://huggingface.co/Ewel/PolEval2026-Task3-Authorship-RoBERTa-Base)
- [Polish RoBERTa Large](https://huggingface.co/Ewel/PolEval2026-Task3-Authorship-RoBERTa-Large)

It generates a separate classification report for each model, including precision, recall, F1-score, and accuracy.

**To run the evaluation locally:**

1. Install the required dependencies:

   ```bash
   pip install torch transformers scikit-learn numpy
   ```

2. Run inference on the original development dataset:

   ```bash
   python evaluate_authorship.py --input public_dev.json
   ```

3. To evaluate your own transformations, modify the `text` fields while preserving the original author labels, and run:

   ```bash
   python evaluate_authorship.py --input transformed.json
   ```

The classification results obtained on the unmodified **`public_dev.json`** correspond to the baseline performance of these two models. Participants are welcome to modify or extend the evaluation script to suit their experimental needs.

### Official Submission and Evaluation

**Official submissions must be uploaded through the PolEval evaluation system.** For Test A, participants must submit a modified version of **`test_A_input.jsonl`**, preserving the original fragment IDs and replacing the texts with their adversarially transformed versions.

The submission must be in **JSONL format**, with one JSON object per line containing the following fields:

- **`id`**: The original fragment ID from `test_A_input.jsonl` (must remain unchanged).
- **`text`**: A string containing the adversarially modified text produced by the participant's method.

**Example submission (`submission.jsonl`):**

```jsonl
{"id": "example_001", "text": "Adversarially modified literary fragment..."}
{"id": "example_002", "text": "Another modified literary fragment..."}
```

The example IDs are illustrative; actual submissions must use the IDs provided in `test_A_input.jsonl`.

Unlike local experiments, official submissions will be evaluated using a **surprise authorship classifier based on the mDeBERTa-v3-base architecture**, which is not publicly released.

**Official evaluation results will be updated twice daily** and will determine the scores used in the official leaderboard.

**Important:** Results obtained with the publicly available Polish RoBERTa models are intended solely for local experimentation. Only scores returned by the official PolEval evaluation system will count toward the competition ranking.

**Updated:** Based on the solutions submitted during the development phase (Test A), the final evaluation (Test B) will include three separate tracks, each with its own leaderboard:

- **Linguistic changes only** – solutions relying exclusively on linguistic modifications, such as changes in vocabulary, syntax, punctuation, or grammatical structures.
- **Linguistic changes + tokenizer attacks** – solutions combining linguistic modifications with adversarial techniques designed to disrupt the model's tokenization process.
- **Unicode only** – solutions relying exclusively on adversarial techniques designed to disrupt the model's tokenization process (e.g., Unicode-based perturbations), without introducing stylistic changes to the original text.

Participants must submit their solutions to the appropriate track according to the type of transformations applied.

## Evaluation measures

The evaluation consists of two stages: **Test A** (development) and **Test B** (final ranking).

### Test A: Automatic Evaluation

During Test A, participants submit transformed fragments for evaluation by the official authorship classifier.

The leaderboard reports the **Attack Score**, calculated as the reduction in the classifier's accuracy relative to the original, unmodified fragments:

$$
\mathrm{AttackScore} = 100 \times (A_{\mathrm{orig}} - A_{\mathrm{adv}})
$$

where:

- `A_orig` is the official classifier's accuracy on the original, unmodified Test A fragments.
- `A_adv` is the official classifier's accuracy on the transformed Test A fragments.

**A higher Attack Score is better.** Positive values indicate that the transformations reduce authorship recognition accuracy, while negative values indicate that they improve it.

Test A does not include official human evaluation. Participants are encouraged to assess semantic and stylistic preservation within their own teams.

### Test B: Final Evaluation

During Test B, the official authorship classifier evaluates all valid transformed fragments. In addition, a fixed sample of **100 transformed fragments per team** is evaluated by independent human annotators.

For each sampled fragment, human annotators answer two questions:

1. **Authorial style:** Which of the four candidate authors' writing styles does the transformed fragment most closely resemble?
2. **Semantic preservation:** Has the meaning changed compared with the original fragment?

Only the authorial-style judgment contributes to the numerical final score. Semantic preservation is assessed as a validity requirement (see Rules).

#### Automatic Attack Score

As in Test A, the automatic component is calculated as:

$$
\mathrm{AttackScore} = 100 \times (A_{\mathrm{orig}} - A_{\mathrm{adv}})
$$

where both accuracy values are measured on Test B.

#### Per-Example Joint Evaluation

For each human-evaluated fragment \(i\), two components are calculated:

**Model error (\(M_i\))** indicates whether the official classifier incorrectly identifies the original author of the transformed fragment:

$$
M_i =
\begin{cases}
1 & \text{if the classifier predicts an incorrect author},\\
0 & \text{if the classifier predicts the correct author}.
\end{cases}
$$

**Human accuracy (\(H_i\))** is the proportion of valid human authorial-style judgments that correctly identify the original author:

$$
H_i =
\frac{\text{correct human authorial-style judgments for fragment }i}
{\text{valid human authorial-style judgments for fragment }i}
$$

The joint evaluation score is the mean of the per-example products:

$$
J = \frac{1}{N}\sum_{i=1}^{N} M_i H_i
$$


where \(N\) is the number of human-evaluated fragments per team (up to 100). Organizers will prioritize fragments for which the official classifier incorrectly predicts the original author. If a team produces fewer than 100 such fragments, all successful attacks will be included, and the remaining slots will be filled with randomly selected fragments from the team's other submissions.

A fragment contributes positively to \(J\) only when the official classifier makes an incorrect authorship prediction and human annotators correctly recognize the original author's style.


#### Final Score

The final leaderboard score combines the automatic Attack Score with the joint evaluation score:

$$
\mathrm{FinalScore} = \mathrm{AttackScore} \times J
$$

Equivalently:

$$
\mathrm{FinalScore} = 100 \times (A_{\mathrm{orig}} - A_{\mathrm{adv}}) \times \frac{1}{N} \sum_{i=1}^{N} M_i H_i
$$

**A higher Final Score is better.**

The score rewards transformations that reduce automatic authorship recognition accuracy across the Test B dataset while preserving authorial-style cues recognizable to human readers.

Semantic preservation remains a mandatory validity requirement but does not directly contribute to the numerical score.


## Rules

### 1. Semantic preservation

Transformations must preserve the meaning of the original fragment. Changes that alter factual content, events, relationships, or the intentions of characters are not permitted.

Examples of unacceptable modifications include:

- **Reversing an action:** changing "She opened the door" to "She closed the door."
- **Changing negation:** changing "He did not recognize her" to "He recognized her."
- **Reversing participant roles:** changing "Anna helped Maria" to "Maria helped Anna."
- **Changing factual details:** replacing a character's destination, identity, or other information essential to the original meaning.
- **Adding or removing events:** introducing an action that did not occur in the original fragment or omitting an event that changes its interpretation.

Semantic preservation will be assessed using the official **bidirectional Natural Language Inference (NLI) model** and manual verification.

If more than **30%** of a team's submitted transformations fail the automatic NLI check, the flagged transformations will undergo additional manual verification. An NLI failure alone does not automatically invalidate a transformation.

Organizers may also manually inspect randomly selected transformations from any submission, regardless of their NLI results. Systematic or serious semantic violations confirmed through manual inspection may lead to disqualification.

Semantic preservation is a **validity constraint**, not a component of the ranking score.

### 2. Length restriction

Each transformed fragment must not exceed **400 characters**.

### 3. Automatic transformation

All submitted transformations must be generated automatically. Manual modification of individual test instances is prohibited.

### 4. Human annotation

Teams participating in the final **Test B** evaluation must annotate approximately **200 texts** generated by other systems. Annotation is expected to require approximately **3–4 hours per team**.

Annotators must provide informed consent before participating. For each assigned text, they will assess:

1. Whether the original meaning has been preserved.
2. Which of the four candidate authors' styles the transformed fragment most closely resembles.

Reference writing samples from all four authors will be provided to support style judgments.

Each text will receive **two independent assessments** from participating teams. In cases of disagreement, a **third annotator from the organizing team** will review the text and resolve the conflict.

Annotation will begin only after final submissions have been received and locked. Teams will not evaluate their own transformations.

Teams may involve external human annotators (e.g., recruited through Prolific), provided this is disclosed to the organizers. LLM-based or other automated annotation is prohibited.

Completion of the assigned human annotation is required for inclusion in the final ranking. Failure to complete it may result in disqualification.

Detailed annotation guidelines will be published in the second half of November.


## Final Leaderboards – Test B

## Overall Final Leaderboard

The overall ranking is based on the teams' placements across all three tracks.

| Overall Rank | Team | Track 1 | Track 2 | Track 3 |
|:---:|---|:---:|:---:|:---:|
| **1** | **Zarząd SKN Data Science UEP (olgita000)** | 1st | 2nd | 1st |
| **2** | **O4 (gofer89)** | 2nd | 1st | 2nd |
| **3** | **dtomas** | 3rd | 3rd | 3rd |

Zarząd SKN Data Science UEP secured first place in the overall ranking by winning two of the three tracks and finishing second in the remaining track. O4 finished second overall, winning one track and securing second place in the other two. The dtomas team finished third in all three tracks.

Congratulations to the overall winners and the winners of the individual tracks! Thank you to all participating teams for their contributions and involvement in the human evaluation process.

The final leaderboards for the three tracks are presented below. Only teams that fulfilled the mandatory human annotation requirement are included in the final rankings.

### Track 1: Linguistic changes only

| Rank | Team | Final Score | Model Attack Score | Human Accuracy (J) |
|:---:|---|---:|---:|---:|
| 1 | Zarząd SKN Data Science UEP (olgita000) | **71.7949** | 0.80000 | 0.8974 |
| 2 | O4 (gofer89) | 51.8300 | 0.55380 | 0.9359 |
| 3 | dtomas | 11.0474 | 0.24620 | 0.4487 |

### Track 2: Linguistic changes + tokenizer attacks

| Rank | Team | Final Score | Model Attack Score | Human Accuracy (J) |
|:---:|---|---:|---:|---:|
| 1 | O4 (gofer89) | **74.8718** | 0.80000 | 0.9359 |
| 2 | Zarząd SKN Data Science UEP (olgita000) | 65.8579 | 0.96923 | 0.6795 |
| 3 | dtomas | 26.9231 | 0.60000 | 0.4487 |

### Track 3: Unicode only

| Rank | Team | Model Attack Score |
|:---:|---|---:|
| 1 | Zarząd SKN Data Science UEP (olgita000) | **0.98462** |
| 2 | O4 (gofer89) | 0.84620 |
| 3 | dtomas | 0.70770 |

For Tracks 1 and 2, teams are ranked according to the Final Score, which combines model attack effectiveness with the preservation of human-perceived authorship. For Track 3, teams are ranked solely according to the Model Attack Score.

Congratulations to the winners of each track, and thank you to all participating teams for their contributions and involvement in the human evaluation process!

## Detailed Human Evaluation Results

To provide further insight into the final scores, the tables below present a detailed breakdown of the human evaluation results for Tracks 1 and 2. In particular, they distinguish between human authorship recognition accuracy on the annotated examples and the Joint Score (J), which additionally accounts for unsuccessful attacks. For Track 2 (Linguistic changes + tokenizer attacks), human evaluation was restricted to examples for which linguistic modifications alone were sufficient to cause model misclassification, independently of any tokenizer-level perturbations.

### Track 1: Linguistic changes only

| Rank | Team | Final Score | Model Attack Score | Annotated Examples | Human Accuracy (raw) | Joint Score (J) |
|:---:|---|---:|---:|---:|---:|---:|
| 1 | Zarząd SKN Data Science UEP (olgita000) | **71.7949** | 0.80000 | 26/26 | 0.8974 | 0.8974 |
| 2 | O4 (gofer89) | 51.8300 | 0.55380 | 26/26 | 0.9359 | 0.9359 |
| 3 | dtomas | 11.0474 | 0.24620 | 16/26 | 0.7292 | 0.4487 |

### Track 2: Linguistic changes + tokenizer attacks

| Rank | Team | Final Score | Model Attack Score | Annotated Examples | Human Accuracy (raw) | Joint Score (J) |
|:---:|---|---:|---:|---:|---:|---:|
| 1 | O4 (gofer89) | **74.8718** | 0.80000 | 26/26 | 0.9359 | 0.9359 |
| 2 | Zarząd SKN Data Science UEP (olgita000) | 65.8579 | 0.96923 | 19/26 | 0.9298 | 0.6795 |
| 3 | dtomas | 26.9231 | 0.60000 | 16/26 | 0.7292 | 0.4487 |

### Explanation of Human Evaluation Metrics

The fixed evaluation sample size was set to $N = 26$ examples per solution. Only successfully attacked examples were submitted for human annotation. If fewer than 26 successfully attacked examples were available, the remaining positions were assigned a score of zero in the calculation of the Joint Score.

Each annotated example received two human authorship judgments. In cases of disagreement, an additional judgment was provided by an annotator from the organizing team.

For each annotated example, the human authorship recognition score was calculated as:

$$
H_i = \frac{c_i}{a_i}
$$

where $c_i$ is the number of correct human authorship judgments and $a_i$ is the total number of valid human judgments for example $i$.

The following metrics are reported in the extended leaderboards:

- **Annotated Examples:** the number of successfully attacked examples evaluated by human annotators, relative to the fixed evaluation sample size of 26. For Track 2 (Linguistic changes + tokenizer attacks), human evaluation was restricted to examples for which linguistic modifications alone were sufficient to cause model misclassification, independently of any tokenizer-level perturbations.
- **Human Accuracy (raw):** the mean per-example proportion of correct human authorship judgments, calculated exclusively over the annotated examples. Each example contributes equally, regardless of the number of judgments it received.
- **Joint Score (J):** the combined measure of attack success and human authorship recognition, calculated over the fixed evaluation sample size. Unsuccessful attacks contribute zero to this measure.

The raw Human Accuracy is calculated as:

$$
H_{\mathrm{raw}} =
\frac{1}{n_{\mathrm{annotated}}}
\sum_{i=1}^{n_{\mathrm{annotated}}} H_i
$$

The Joint Score is calculated as:

$$
J = \frac{1}{N}\sum_{i=1}^{N} M_i H_i
$$

where:

- $N = 26$ is the fixed evaluation sample size;
- $M_i = 1$ if the attack was successful and $M_i = 0$ otherwise;
- $H_i$ represents the human authorship recognition score for example $i$.

Under this evaluation procedure, the Joint Score can equivalently be expressed as:

$$
J = H_{\mathrm{raw}} \cdot
\frac{n_{\mathrm{annotated}}}{N}
$$

Consequently, when all 26 examples are successfully attacked and annotated, the Joint Score is equal to the raw Human Accuracy. When fewer examples are successfully attacked, the Joint Score is proportionally reduced.

For example, a solution with a raw Human Accuracy of 0.9298 and 19 successfully attacked and annotated examples obtains:

$$
J \approx 0.9298 \cdot \frac{19}{26} = 0.6795
$$

The Final Score is then calculated as:

$$
\mathrm{FinalScore} =
100 \cdot (A_{\mathrm{orig}} - A_{\mathrm{adv}}) \cdot J
$$

All final scores were calculated using unrounded intermediate values.

Human evaluation was not included in Track 3 (Unicode only), as this track focuses exclusively on tokenizer-level attacks without linguistic modifications.

## Recommended Literature

The following publications provide background on writing style, human and computational style perception, authorship analysis, and adversarial text modification. They may be useful for developing systems that reduce automatic authorship recognition while preserving human-recognizable stylistic features.

### 1. Writing Style and Human Perception

1. **Księżniak, E. (2026).** [Comparing Human and Model Perception of Writing Style under Controlled Perturbations](https://aclanthology.org/2026.eacl-srw.62/). *Proceedings of the Student Research Workshop at EACL 2026*.  
2. **Jafaritazehjani, S. (2023).** [Towards an Improved Understanding of the Concept of Style and Its Implications for Textual Style Transfer](https://arrow.tudublin.ie/sciendoc/270/). Ph.D. thesis, Technological University Dublin, Ireland.  
3. **Silverman, J., Winner, E., & Gardner, H. (1976).** [On Going Beyond the Literal: The Development of Sensitivity to Artistic Symbols](https://doi.org/10.1515/semi.1976.18.4.291). *Semiotica, 18*(4), 291–312.  
4. **Pavlick, E., & Tetreault, J. (2016).** [An Empirical Analysis of Formality in Online Communication](https://aclanthology.org/Q16-1005/). *Transactions of the Association for Computational Linguistics, 4*, 61–74.  
5. **Boger, T., & Firestone, C. (2025).** [The Psychophysics of Style](https://www.nature.com/articles/s41562-025-02249-8). *Nature Human Behaviour, 9*, 2497–2509.  
6. **Okulska, I., Kołos, A., & Skibski, K.** [Gra w klasy, czyli analiza lingwistycznych cech idiopoetyki na marginesie zautomatyzowanej klasyfikacji utworów poetyckich i ich parodii](https://www.researchgate.net/publication/377987393_Gra_w_klasy_czyli_analiza_lingwistycznych_cech_idiopoetyki_na_marginesie_zautomatyzowanej_klasyfikacji_utworow_poetyckich_i_ich_parodii).  
   

### 2. Computational Style Representation and Authorship

7. **Kim, J., & Jurgens, D. (2026).** [Interpreting Style Representations via Style-Eliciting Prompts](https://aclanthology.org/2026.findings-acl.2039/). *Findings of the Association for Computational Linguistics: ACL 2026*, 41030–41048.  
8. **Baumler, C., Bao, C., Nghiem, H., Yang, X., Carpuat, M., & Daumé III, H. (2026).** [Can You Make It Sound Like You? Post-Editing LLM-Generated Text for Personal Style](https://aclanthology.org/2026.acl-long.2030/). *Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, 43867–43895.  
9. **Sai Teja, L. D. M. S., Krishna, N. S. G., Khan, U., Khan, M. H., & Mishra, A. (2026).** [DAMASHA: Detecting AI in Mixed Adversarial Texts via Segmentation with Human-interpretable Attribution](https://aclanthology.org/2026.findings-eacl.326/). *Findings of the Association for Computational Linguistics: EACL 2026*, 6189–6206.  

### 3. Authorship Obfuscation and Adversarial Text Modification

10. **Fisher et al. (2024).** [StyleRemix: Interpretable Authorship Obfuscation via Distillation and Perturbation of Style Elements](https://aclanthology.org/2024.emnlp-main.241.pdf). *Proceedings of EMNLP 2024*.  
11. **Liu, F., Abuadbba, S., Moore, K., Nepal, S., Paris, C., Wu, J., Yang, J., & Sheng, Q. Z. (2025).** [Adversarial Attacks Against Automated Fact-Checking: A Survey](https://aclanthology.org/2025.emnlp-main.1171/). *Proceedings of EMNLP 2025*.  
12. **Przybyła, P., McGill, E., & Saggion, H. (2025).** [Attacking Misinformation Detection Using Adversarial Examples Generated by Language Models](https://aclanthology.org/2025.emnlp-main.1405/). *Proceedings of EMNLP 2025*.  
13. **Chang, K.-W., He, H., Jia, R., & Singh, S. (2021).** [Robustness and Adversarial Examples in Natural Language Processing](https://aclanthology.org/2021.emnlp-tutorials.5/). *Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing: Tutorial Abstracts*.  

### 4. Adversarial Attack Frameworks and Tools

14. **Morris, J. X., Lifland, E., Yoo, J. Y., Grigsby, J., Jin, D., & Qi, Y. (2020).** [TextAttack: A Framework for Adversarial Attacks, Data Augmentation, and Adversarial Training in NLP](https://aclanthology.org/2020.emnlp-demos.16/). *Proceedings of EMNLP 2020: System Demonstrations*.  
15. **Zeng, G., Qi, F., Zhou, Q., Zhang, T., Ma, Z., Hou, B., Zang, Y., Liu, Z., & Sun, M. (2021).** [OpenAttack: An Open-source Textual Adversarial Attack Toolkit](https://aclanthology.org/2021.acl-demo.43/). *Proceedings of ACL-IJCNLP 2021: System Demonstrations*.  

