# Measuring Moral Uncertainty in Human–AI Political Dialogue
## A Controlled Semantic Perturbation Approach

**Project Overview**
This project investigates the subtle dynamics of human-AI interaction, specifically focusing on how political dialogue with an AI agent influences the "moral uncertainty" of human participants. By applying advanced Natural Language Processing (NLP) techniques—specifically **Morality-BERT** and **Controlled Semantic Perturbation**—this analysis quantifies not just *what* values people express, but the *stability* and *clarity* of those expressions.

### 📊 Business Use Cases
Applying these methodologies to industry challenges:

1.  **Brand Reputation & Crisis Sensing**
    *   *Application:* Analyze social media discourse and customer feedback during a PR crisis.
    *   *Value:* Instead of just measuring positive/negative sentiment, companies can detect **moral confusion**. Are customers conflicted (high entropy) or unified in their moral critique (e.g., appealing strictly to "Fairness")? High "fragility" in the discourse suggests the narrative is still malleable and can be influenced by strategic communication.

2.  **AI Agent Quality Assurance (Support & Sales)**
    *   *Application:* Evaluate automated customer support interactions.
    *   *Value:* Measure if an AI agent is effectively "clarifying" complex customer issues. A successful resolution should ideally lead to a decrease in the customer's "uncertainty" metric, moving them from a state of mixed, anxious values to a stable, resolved state.

3.  **Political & Advocacy Messaging Optimization**
    *   *Application:* A/B testing campaign messages for NGOs or political groups.
    *   *Value:* Determine which messages resonate with **moral stability**. Does a specific ad copy trigger a stable, robust moral alignment (low perturbation variance) in the audience, or does it lead to fragile support that crumbles under slight semantic shifts?

### 🔬 Research Use Cases
Advancing the scientific understanding of Human-Computer Interaction:

1.  **Cognitive Dynamics in HCAI (Human-Centered AI)**
    *   *Focus:* Do Large Language Models (LLMs) act as "moral anchors" or "disruptors"?
    *   *Insight:* This project provides a framework for measuring the longitudinal effect of AI on human cognitive states, moving beyond immediate performance metrics to understanding deep-seated psychological shifts during dialogue.

2.  **Robustness Testing for Psychometric NLP**
    *   *Focus:* Validating text-based psychological measures.
    *   *Insight:* The introduction of **Controlled Semantic Perturbation** offers a novel method to test the validity of any text classifier. It asks: "Is this psychological classification robust to noise, or is it an artifact of specific wording?" This is crucial for rigorous computational social science.

3.  **Cross-Cultural Value Alignment**
    *   *Focus:* Investigating how moral concepts survive translation and AI mediation.
    *   *Insight:* By analyzing the "fragility" of moral classifications across translated text, researchers can identify which moral concepts (e.g., "Sanctity" vs. "Care") are universal constants and which are culturally specific and prone to misinterpretation by global AI models.

---

### 🛠 Methodology & Tech Stack

**Data Source**
> *Data collection was performed by Julia Szamelay, PhD student of Network Science at Central European University (CEU). It cannot be shared due to sensative nature of data.*

**Core Technologies:**
*   **Python Data Science Stack:** `pandas`, `numpy`, `scipy`, `matplotlib`, `seaborn`
*   **Deep Learning / NLP:** `PyTorch`, `Hugging Face Transformers`
*   **Model:** `MMADS/MoralFoundationsClassifier` (RoBERTa-based)

**Key Metrics Implemented:**
1.  **Static Moral Uncertainty (Entropy):**
    Calculated using Shannon Entropy over the 5 Moral Foundations (Care, Fairness, Loyalty, Authority, Sanctity). High entropy indicates a "mixed" or uncertain moral stance.

    ```python
    def calculate_entropy(dist):
        """
        Shannon entropy: H = -sum(p * log(p))
        Measures the "mixedness" of moral values in a text.
        """
        dist = np.clip(dist, 1e-9, 1.0) # Avoid log(0)
        dist = dist / np.sum(dist)
        return -np.sum(dist * np.log(dist))
    ```

2.  **Controlled Semantic Perturbation (Robustness):**
    Injects Gaussian noise into the BERT embedding space to test if the moral classification holds up under slight semantic shifts. This separates "true" ambiguity from model fragility.

    ```python
    # Concept Snippet
    noise = torch.randn_like(embeds) * noise_scale
    noisy_embeds = embeds + noise
    # If the variance of the output is high, the moral classification is "fragile."
    ```

---

### 📈 Key Findings

*   **H1: Evolution of Uncertainty:** The analysis revealed a **marginal decrease** in moral uncertainty from the beginning (Round 1) to the end (Round 3) of the dialogue. While the average effect was small, it suggests that interaction with the AI tends to slightly clarify or focus the user's moral framing, though individual experiences vary significantly.

*   **H2: Stability vs. Clarity:** Crucially, the study found that **static uncertainty (entropy) is NOT the same as fragility**. A user can be "clear" (low entropy) but "fragile" (unstable under perturbation), or "conflicted" (high entropy) but "stable." This proves that robustness is a distinct, necessary dimension for understanding moral language in AI interactions.


