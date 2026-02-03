# SP_TTS: StyleTTS 2 with Prompt-Based Control

SP_TTS is an extension of [StyleTTS 2](https://github.com/yl4579/StyleTTS2) that integrates **PromptTTS** modules to enable text-prompt-based style control alongside reference audio. This allows for precise manipulation of prosody and emotion via natural language prompts while retaining the high-fidelity speech synthesis of StyleTTS 2.

## Architecture & Methods

The core innovation in SP_TTS lies in how it integrates multiple style sources (Reference Audio + Text Prompts) into the StyleTTS 2 architecture. We employ several key methods derived from our architectural analysis:

### 1. AdaMIN (Adaptive Multi-Instance Normalization) - *Method 3*

To handle multiple style inputs—specifically the **Acoustic Style** (from reference audio) and the **Prompt Style** (from text descriptions)—we introduce **AdaMIN**. Unlike standard AdaIN which conditions on a single style vector, AdaMIN computes a weighted mixture of multiple style conditions.

**Formula:**
$$\ 	extrm{AdaMIN}(x, \{y_i\}) = \sum_i \rho_i \cdot \textrm{AdaIN}(x, y_i) $$ 
Where:
- $x$ is the content feature map.
- $\{y_i\}$ is the set of style vectors (e.g., $y_0$=Acoustic, $y_1$=Prompt).
- $\rho_i$ are learnable mixing coefficients (softmax-normalized).

**Implementation:**
The `AdaMinResBlk1d` replaces standard residual blocks in the **Decoder** and **Prosody Predictor**. It takes a list of style vectors and applies AdaMIN to normalize the feature maps, allowing the model to dynamically balance between speaker identity and prompted style.

### 2. Multi-Style Diffusion - *Method 6*

The diffusion model (Style Diffusion) is trained to generate style vectors that are conditioned on a concatenation of multiple style sources. This enables the model to generate a target style that respects both the speaker's timbre and the text prompt's instructions.

**Conditioning:**
The diffusion model is conditioned on the concatenation of:
1.  **Acoustic Style ($s_{acoustic}$)**: Extracted from reference audio (timbre, speaker identity).
2.  **Prompt Style ($s_{prompt}$)**: Extracted from text prompts using the PromptTTS encoder.
3.  **Prosodic Style ($s_{prosody}$)**: Extracted from reference audio (pitch, rhythm).

$$ 
Condition = [s_{acoustic}, s_{prompt}, s_{prosody}] 
$$ 

During training (`train_second.py`), these styles are concatenated and passed to the diffusion sampler, allowing the model to learn the joint distribution of these features.

### 3. Multi-Style Prosody & Duration Prediction - *Method 5*

The `ProsodyPredictor` (handling F0, Energy, and Duration) uses **AdaMIN** blocks (`AdaMinResBlk1d`). This allows the predictor to receive both the reference audio style and the prompt style. Consequently, the predicted prosody (intonation and rhythm) is directly influenced by the "angry", "happy", or "sad" instructions from the text prompt, rather than just the reference audio.

## Implementation Status

- **`models.py`**:
    - [x] **`AdaMIN1d`**: Implemented. Computes the weighted mixture of styles.
    - [x] **`AdaMinResBlk1d`**: Implemented. Applies AdaMIN within a residual block structure.
    - [x] **`ProsodyPredictor`**: Updated to use `AdaMinResBlk1d` for F0 and Energy prediction.
    - [x] **`Decoder` (HiFi-GAN/iSTFTNet)**: Logic integrated to accept `num_styles` and use `AdaMIN`.

- **`train_second.py`**:
    - [x] **Style Concatenation**: Implemented logic to concatenate `[ref_ss, ref_ps, ref_sp]` for diffusion conditioning.
    - [x] **PromptTTS Integration**: Calls the `prompt_tts` module to extract style embeddings from prompts during the training loop.

## Prerequisites & Usage

### Pre-requisites
1. Python >= 3.7
2. Install requirements:
```bash
pip install -r requirements.txt
```
3. **Data Preparation**: Download and extract [LJSpeech](https://keithito.com/LJ-Speech-Dataset/) or LibriTTS. Upsample to 24kHz.

### Training

**Stage 1 (`train_first.py`)**:
Trains the Text Aligner, Text Encoder, and basic Decoder reconstruction.
```bash
accelerate launch train_first.py --config_path ./Configs/config.yml
```

**Stage 2 (`train_second.py`)**:
Trains the Diffusion model and Prosody Predictors with PromptTTS integration.
```bash
python train_second.py --config_path ./Configs/config.yml
```

## References
- [StyleTTS 2](https://github.com/yl4579/StyleTTS2)
- [EmotiVoice](https://github.com/netease-youdao/EmotiVoice)
- [PromptTTS](https://prompttts.github.io/)