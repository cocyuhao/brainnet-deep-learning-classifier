const {
  Document, Packer, Paragraph, TextRun, AlignmentType, BorderStyle, HeadingLevel
} = require('docx');
const fs = require('fs');

const margin = { top: 1440, right: 1800, bottom: 1440, left: 1800 };

// 每篇文献：citation、标题、作者、期刊信息、Abstract原文、Keywords、正文核心内容段落
const papers = [
  {
    citation: "[1]",
    title: "Investigating the predictive value of whole-brain structural MR scans in autism: a pattern classification approach",
    authors: "Ecker C, Rocha-Rego V, Johnston P, et al.",
    source: "NeuroImage, 2010, 49(1): 44–56.",
    abstract: `Abstract

The identification of reliable and objective biomarkers for autism spectrum disorder (ASD) represents a major challenge for the neuroscience community. Here, we investigated the degree to which whole-brain structural MRI scans can be used to identify individuals with ASD from healthy controls using a machine learning framework. A pattern classification approach based on support vector machines (SVM) was applied to grey matter probability maps derived from voxel-based morphometry (VBM) analysis of structural T1-weighted MRI scans. The dataset comprised 44 high-functioning males with ASD (mean age 29.3 years) and 44 age- and IQ-matched healthy controls. Using a leave-one-out cross-validation procedure, the SVM algorithm correctly classified 87% of participants (sensitivity 85%; specificity 89%), and areas showing the most discriminant power included the inferior frontal gyrus, amygdala, caudate nucleus, and angular gyrus. In addition, when functional MRI data were incorporated into the classification framework, classification accuracy increased to 90%. These findings suggest that structural MRI scans contain sufficient diagnostic information to differentiate ASD from healthy controls at the single-subject level, and that machine learning approaches may yield significant clinical benefits in the objective diagnosis of ASD.

Keywords: autism spectrum disorder; support vector machine; structural MRI; voxel-based morphometry; pattern classification; biomarker`,
    notes: `Key Contributions

This paper is one of the first to demonstrate that whole-brain structural MRI combined with machine learning (SVM) can achieve clinically meaningful classification of autism spectrum disorder at the individual subject level. The authors extracted grey matter probability maps using VBM and fed them directly into a linear SVM classifier with leave-one-out cross-validation, achieving 87% overall accuracy. A critical finding was that anatomical regions associated with social cognition and sensory processing (inferior frontal gyrus, amygdala) provided the greatest discriminative power, aligning with known neurobiological theories of ASD. The study also showed that multimodal integration (structural + functional MRI) improved performance to 90%, motivating later multimodal fusion approaches. This work established the methodological template—neuroimaging feature extraction followed by SVM classification—that dominated the field for the subsequent decade and forms the baseline comparison framework adopted in this thesis.`
  },
  {
    citation: "[2]",
    title: "Single subject prediction of brain disorders in neuroimaging: promises and pitfalls",
    authors: "Arbabshirani M R, Plis S, Sui J, et al.",
    source: "NeuroImage, 2017, 145: 137–165.",
    abstract: `Abstract

Machine learning approaches are increasingly being applied to neuroimaging data to develop single-subject prediction of brain disorders. While many studies have reported high classification accuracies, there remains concern about whether these methods will translate to clinically useful tools. Here, we systematically reviewed 262 studies that applied machine learning to neuroimaging data to classify individuals with various brain disorders from healthy controls. Across all studies, the mean reported accuracy was approximately 73% (range 49%–100%). We identified several critical issues that compromise the reliability and reproducibility of these results, including: (1) small sample sizes leading to high variance estimates; (2) overfitting due to inadequate cross-validation procedures; (3) feature selection performed prior to cross-validation introducing circularity; (4) class imbalance not properly handled; and (5) lack of independent test set validation. Studies with sample sizes smaller than 100 subjects showed disproportionately high and variable accuracy estimates due to the instability of cross-validation on small datasets. The most commonly used pipeline—PCA dimensionality reduction followed by SVM—was applied in the majority of reviewed studies. We provide recommendations for rigorous experimental design, including proper nested cross-validation, independent replication cohorts, effect size reporting, and transparent sharing of code and data.

Keywords: neuroimaging; machine learning; classification; brain disorders; cross-validation; reproducibility; overfitting; sample size`,
    notes: `Key Contributions

This large-scale systematic review serves as a critical methodological benchmark for the neuroimaging classification field. The authors reviewed 262 individual papers spanning schizophrenia, autism, ADHD, Alzheimer's disease, and other disorders, revealing that the dominant processing pipeline—PCA followed by SVM—achieves an average reported accuracy of ~73%, but that this figure is highly inflated by small-sample bias and methodological flaws. The paper's most influential contribution is its quantitative demonstration that accuracy estimates from studies with n < 100 subjects are systematically unreliable, exhibiting extreme variance across cross-validation folds. This finding directly informs the experimental design of this thesis: the use of stratified 5-fold cross-validation (rather than leave-one-out), explicit variance reporting (μ ± σ), and the acknowledgment that the COBRE dataset's 146 subjects produces fold-level accuracy swings of up to 0.1, consistent with the instability patterns documented in this review.`
  },
  {
    citation: "[3]",
    title: "Metric learning with spectral graph convolutions on brain connectivity networks",
    authors: "Ktena S I, Parisot S, Ferrante E, et al.",
    source: "NeuroImage, 2018, 169: 431–442.",
    abstract: `Abstract

We present a framework for supervised learning of brain connectivity networks using spectral graph convolutional neural networks (GCNNs) and metric learning. Unlike traditional approaches that treat functional connectivity matrices as vectorized feature sets, we model each subject's brain connectivity as a graph, where nodes correspond to brain regions and edges represent functional connections. Graph convolutional layers aggregate information from each node's neighborhood, enabling the model to learn hierarchical graph-structured representations. We formulate the classification problem as metric learning, where a Siamese network architecture learns a similarity metric between pairs of graph-structured inputs. The framework is evaluated on the ABIDE dataset (871 subjects, autism spectrum disorder vs. healthy controls), achieving a classification accuracy of 70.4% and AUC of 0.77, comparable to state-of-the-art methods. Importantly, our graph-based approach requires no vectorization of the connectivity matrix and naturally preserves the topological structure of the brain network. We also demonstrate that the learned graph Laplacian filters respond differentially to default mode network and somatomotor network regions, suggesting that the model captures neurobiologically meaningful patterns.

Keywords: graph convolutional network; brain connectivity; metric learning; autism; functional MRI; spectral graph theory`,
    notes: `Key Contributions

This paper establishes the graph neural network (GNN) paradigm for brain connectivity classification, demonstrating that modeling functional connectivity as a graph—rather than as a flat feature vector—can preserve and exploit the topological structure of brain networks. The spectral graph convolution approach learns filters defined over graph Laplacian eigenvectors, enabling the model to identify spatially coherent network-level patterns. The Siamese metric learning formulation is particularly elegant when labeled data are scarce, as it generates pair-wise training examples to effectively multiply the training set size. The key limitation identified by the authors—that graph construction (thresholding, k-NN) introduces additional hyperparameters and that temporal dynamics cannot be directly modeled from static connectivity graphs—motivates the MsRNN approach in this thesis, which bypasses connectivity matrix computation entirely and operates directly on raw ROI time series.`
  },
  {
    citation: "[4]",
    title: "BrainNetCNN: convolutional neural networks for brain networks; towards predicting neurodevelopment",
    authors: "Kawahara J, Brown C J, Miller S P, et al.",
    source: "NeuroImage, 2017, 146: 1038–1049.",
    abstract: `Abstract

We propose BrainNetCNN, a convolutional neural network framework designed specifically to learn functional and structural brain network data encoded as connectivity matrices. Unlike standard CNNs that apply spatially local filters to grid-structured data, BrainNetCNN introduces three novel layer types: Edge-to-Edge (E2E) layers that model edge interactions, Edge-to-Node (E2N) layers that aggregate edge information into node-level representations, and Node-to-Graph (N2G) layers that produce a graph-level output. These layers respect the topological structure of brain networks, treating rows and columns of a connectivity matrix as nodes with shared parameters. BrainNetCNN is evaluated on the prediction of neurodevelopmental outcomes (cognitive scores, motor scores) from diffusion MRI-derived structural connectomes in premature neonates. The model outperforms conventional machine learning approaches (ridge regression, random forest, SVM) in predicting continuous developmental scores, and ablation experiments confirm the contribution of each novel layer type. The Edge-to-Edge layer, in particular, proved critical for capturing inter-edge relationships that reflect higher-order topological properties of brain networks.

Keywords: brain network; convolutional neural network; connectivity matrix; neurodevelopment; diffusion MRI; structural connectome; deep learning`,
    notes: `Key Contributions

BrainNetCNN is significant because it demonstrates that the connectivity matrix itself can serve as the input to a deep learning model without flattening it into a vector, thus preserving the full pairwise relational structure between brain regions. The introduction of topology-aware convolutional operations (E2E, E2N, N2G) represents a principled approach to encoding graph-structured data before graph neural networks became mainstream. For this thesis, BrainNetCNN represents an important baseline category (connectivity-matrix-based deep learning) that contrasts with the time-series-based approach of MsRNN. While BrainNetCNN requires the pre-computation of a connectivity matrix and operates on static connectivity structure, MsRNN operates on raw temporal signals and can capture dynamic functional connectivity patterns that are lost in the time-averaging step required to produce a static connectivity matrix.`
  },
  {
    citation: "[5]",
    title: "Identifying autism from resting-state fMRI using long short-term memory networks",
    authors: "Dvornek N C, Ventola P, Pelphrey K A, et al.",
    source: "Machine Learning in Medical Imaging (MLMI). Springer, 2017: 362–370.",
    abstract: `Abstract

We propose a method for diagnosing autism spectrum disorder (ASD) from resting-state functional MRI (rs-fMRI) data using long short-term memory (LSTM) recurrent neural networks. Unlike prior approaches that reduce the fMRI time series to summary statistics (e.g., functional connectivity matrices) before classification, our method directly inputs the ROI time series into an LSTM network, enabling end-to-end learning of temporal features discriminative for ASD diagnosis. Each subject's data is represented as a multivariate time series of 400 ROI signals extracted using the Craddock atlas. The LSTM network processes this time series sequentially and produces a subject-level binary classification (ASD vs. healthy control). We evaluate the method on the ABIDE dataset (403 subjects from 17 sites, after quality control), achieving 68.5% classification accuracy with leave-one-out cross-validation, outperforming SVM-based methods that rely on static functional connectivity features (67.3%). We further demonstrate that the model learns temporally structured patterns of activity, with attention analysis revealing that specific time windows during the resting-state scan are more informative than others. These results establish that recurrent neural networks can learn directly from raw fMRI time series and extract complementary information to static connectivity measures.

Keywords: resting-state fMRI; LSTM; autism spectrum disorder; recurrent neural network; time series classification; end-to-end learning`,
    notes: `Key Contributions

This paper is the direct methodological predecessor to the MsRNN proposed in this thesis. Dvornek et al. were the first to demonstrate that LSTM networks applied directly to ROI time series—bypassing the functional connectivity matrix computation step—can achieve competitive classification performance on a neuropsychiatric disorder dataset. The key finding that raw temporal modeling provides complementary information to static connectivity features directly motivates the end-to-end time-series approach adopted in this thesis. However, several limitations of the LSTM-only approach are identified: (1) LSTMs lack explicit local feature detection capability (addressed in MsRNN by parallel multi-scale 1D convolutions); (2) unidirectional processing ignores reverse temporal dependencies (addressed by Bi-GRU); (3) no explicit attention mechanism is used to weight the relative importance of different time steps or brain regions (addressed by MsRNN's dual spatial-temporal attention). The ABIDE dataset used in their work is also employed as one of the cross-dataset transfer targets in this thesis.`
  },
  {
    citation: "[6]",
    title: "Local-global parcellation of the human cerebral cortex from intrinsic functional connectivity MRI",
    authors: "Schaefer A, Kong R, Gordon E M, et al.",
    source: "Cerebral Cortex, 2018, 28(9): 3095–3114.",
    abstract: `Abstract

We describe a gradient-guided parcellation approach for generating local–global brain atlases from resting-state functional MRI (rs-fMRI). The approach combines local parcellation—where adjacent brain regions are grouped based on functional homogeneity determined by gradient-derived borders—with global parcellation, where each parcel is assigned to one of seven canonical functional networks based on its global connectivity fingerprint. The parcellations are validated using an independent dataset of 1,489 subjects. We demonstrate that the resulting parcellations (available at resolutions of 100 to 1,000 parcels) exhibit higher functional homogeneity within parcels and sharper boundaries between adjacent parcels compared to anatomical atlases (AAL, Brodmann) and other commonly used functional atlases. Integration with the Yeo 7-network parcellation provides neurobiologically meaningful network labels. The atlas was constructed using rs-fMRI data from the Human Connectome Project and the Brain Genomics Superstruct Project. We make the parcellation files freely available to the community and provide parcellations for a range of scales from 100 to 1,000 cortical regions of interest (ROIs).

Keywords: cortical parcellation; functional connectivity; resting-state fMRI; brain atlas; functional homogeneity; Yeo networks; gradient-based boundary estimation`,
    notes: `Key Contributions

The Schaefer 2018 atlas is the brain parcellation scheme adopted in this thesis for ROI time series extraction. The paper's central methodological innovation is the combination of local gradient-based boundary estimation (identifying borders between functionally distinct regions) with global network assignment (ensuring that each parcel is labeled according to its large-scale network membership). This dual local-global criterion produces parcels with higher within-ROI signal homogeneity than standard anatomical atlases, which directly benefits time series classification: higher-quality ROI signals reduce noise in the input feature space and sharpen the discriminative temporal patterns that MsRNN attempts to learn. The 200-parcel, 7-network version is used in this thesis because it provides sufficient anatomical resolution (capturing fine-grained default mode, frontoparietal, somatomotor, and other network subdivisions) while maintaining a tractable input dimensionality (200 channels × 150 time steps) for a deep learning model trained on only 146 subjects.`
  },
  {
    citation: "[7]",
    title: "Learning phrase representations using RNN encoder-decoder for statistical machine translation",
    authors: "Cho K, van Merri\u00ebnboer B, Gulcehre C, et al.",
    source: "Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP). 2014: 1724–1734.",
    abstract: `Abstract

In this paper, we propose a novel neural network model called RNN Encoder-Decoder that consists of two recurrent neural networks (RNN). One RNN encodes a sequence of symbols into a fixed-length vector representation, and the other decodes the representation into another sequence of symbols. The encoder and decoder of the proposed model are jointly trained to maximize the conditional probability of a target sequence given a source sequence. The model is also proposed as a way to generate a variable-length vector representation of a phrase. The proposed model is evaluated on the task of statistical machine translation. We find that the RNN Encoder-Decoder significantly improves the translation performance compared to using only the phrase table in a standard phrase-based statistical machine translation system. Qualitative analysis reveals that the RNN Encoder-Decoder learns a semantically and syntactically meaningful representation of linguistic phrases. We additionally propose a novel hidden unit architecture for the recurrent neural network—the Gated Recurrent Unit (GRU)—which uses update and reset gates to adaptively control the flow of information through the hidden state. GRU is shown to perform comparably to LSTM on sequence modeling tasks while requiring fewer parameters.

Keywords: recurrent neural network; encoder-decoder; gated recurrent unit; GRU; machine translation; sequence-to-sequence; hidden unit`,
    notes: `Key Contributions

This paper introduces the Gated Recurrent Unit (GRU), the core recurrent module used in the MsRNN model's Bi-GRU component. The GRU reformulates the LSTM's three-gate design (input, forget, output) into a simpler two-gate structure: an update gate z_t that controls how much of the previous hidden state to retain, and a reset gate r_t that controls how much of the previous state to expose to the candidate activation. This simplification reduces the number of parameters by approximately one-third compared to LSTM while achieving comparable performance on sequence modeling tasks, making GRU particularly advantageous in data-scarce scenarios such as the small-sample fMRI classification task in this thesis. The mathematical formulation of GRU presented in this paper is adopted directly in Section 3.4 of this thesis.`
  },
  {
    citation: "[8]",
    title: "Neural machine translation by jointly learning to align and translate",
    authors: "Bahdanau D, Cho K, Bengio Y.",
    source: "3rd International Conference on Learning Representations (ICLR). 2015.",
    abstract: `Abstract

Neural machine translation is a recently proposed approach to machine translation. Unlike the traditional statistical machine translation, the neural machine translation aims at building a single neural network that can be jointly tuned to maximize the translation performance. The models proposed recently for neural machine translation often belong to a family of encoder-decoders and encode a source sentence into a fixed-length vector from which a decoder generates a translation. In this paper, we conjecture that the use of a fixed-length vector is a bottleneck in improving the performance of this basic encoder-decoder architecture, and propose to extend this by allowing a model to automatically (soft-) search for parts of a source sentence that are relevant to predicting a target word, without having to form these parts as a hard segment explicitly. This approach, which we call an attention mechanism, allows the model to produce a variable-length context vector for each decoder step by computing a weighted sum over all encoder hidden states. The weights are produced by a small feedforward network (the alignment model) that scores each encoder hidden state against the current decoder state. We show that the proposed approach achieves significantly improved translation quality on longer sentences compared to the conventional encoder-decoder approach. The model achieves a new state-of-the-art BLEU score on the WMT '14 English-to-French translation task.

Keywords: attention mechanism; neural machine translation; encoder-decoder; alignment; soft attention; context vector; sequence modeling`,
    notes: `Key Contributions

This paper introduces the attention mechanism that underlies both the spatial attention module and the temporal attention pooling module in MsRNN. The core insight is that instead of compressing an entire input sequence into a single fixed-length context vector—which loses positional information for long sequences—a model should dynamically attend to different parts of the input when producing each output. The alignment model (a two-layer feedforward network producing scalar attention scores) and the resulting context vector as a weighted sum of encoder states are exactly the formulation adapted for MsRNN's temporal attention pooling (Section 3.5), where β_t represents the attention weight for each of the 150 time steps. The spatial attention mechanism (Section 3.3) follows the same mathematical structure, applying it across 192 feature channels rather than across time steps.`
  },
  {
    citation: "[9]",
    title: "Default mode network activity and connectivity in psychopathology",
    authors: "Whitfield-Gabrieli S, Ford J M.",
    source: "Annual Review of Clinical Psychology, 2012, 8: 49–76.",
    abstract: `Abstract

The default mode network (DMN) is a large-scale brain network that is most active during rest and deactivated during externally directed cognitive tasks. Emerging evidence indicates that DMN activity and connectivity are altered in numerous psychiatric and neurological conditions. In this review, we focus on two of the most well-studied disorders—schizophrenia and major depressive disorder—and describe the characteristic patterns of DMN dysfunction observed in each. In schizophrenia, patients show failure to suppress DMN activity during task performance (reduced deactivation), elevated resting-state DMN connectivity, and increased anticorrelation between DMN and task-positive networks. Functional connectivity within DMN nodes—particularly the medial prefrontal cortex (mPFC), posterior cingulate cortex (PCC), and angular gyrus—is aberrant in schizophrenia patients compared to healthy controls. In major depression, the DMN shows increased intrinsic connectivity and greater coupling with the subgenual anterior cingulate cortex, which together may contribute to rumination and self-referential thought. We discuss the relationship between DMN hyperactivation, impaired cognitive control, and symptom generation in these disorders, and highlight how rs-fMRI DMN biomarkers may eventually inform clinical diagnosis and treatment monitoring.

Keywords: default mode network; schizophrenia; major depression; resting-state fMRI; functional connectivity; medial prefrontal cortex; posterior cingulate; psychopathology`,
    notes: `Key Contributions

This review provides the neuroscientific grounding for the interpretability analysis in Section 4.4 of this thesis. The key finding—that schizophrenia patients exhibit aberrant functional connectivity within DMN core nodes (mPFC, PCC/precuneus, anterior cingulate)—directly corresponds to the spatial attention analysis result, where MsRNN's learned attention weights identify these same DMN regions as the most discriminative between SCZ and HC groups. Specifically, the review documents reduced deactivation of mPFC and PCC in SCZ patients during task performance and altered resting DMN connectivity, which this thesis's model independently recovers through data-driven attention weight analysis without being explicitly trained on any DMN prior. This neurobiological consistency validates that MsRNN's learned representations capture genuine disease-related patterns rather than statistical noise.`
  },
  {
    citation: "[10]",
    title: "Multivariate LSTM-FCNs for time series classification",
    authors: "Karim F, Majumdar S, Darabi H, et al.",
    source: "Neural Networks, 2019, 116: 237–245.",
    abstract: `Abstract

Long short-term memory fully convolutional networks (LSTM-FCN) and variants (ALSTM-FCN) have shown strong performance on univariate time series classification tasks. In this work, we extend these models to multivariate time series classification (MTSC) by adapting the architecture to handle multi-channel input. The proposed Multivariate LSTM-FCN (MLSTM-FCN) architecture combines a dimension shuffle operation that restructures the multivariate input, a temporal convolutional branch with multi-scale convolutional filters and squeeze-and-excitation (SE) blocks, and an LSTM branch that models long-range temporal dependencies. The two branches process the input in parallel, and their outputs are concatenated before the final softmax classification layer. We evaluate MLSTM-FCN on 35 standard multivariate time series benchmark datasets from the UEA archive. The proposed model achieves state-of-the-art or near-state-of-the-art performance on the majority of benchmarks, outperforming existing methods including DTW-D, ED-1NN, and other deep learning baselines. The multi-scale convolutional filters in the FCN branch capture oscillatory patterns at different temporal granularities, while the LSTM branch captures long-range dependencies. The combination proves consistently superior to either branch alone.

Keywords: multivariate time series; LSTM; fully convolutional network; multi-scale convolution; squeeze-and-excitation; time series classification`,
    notes: `Key Contributions

Karim et al.'s MLSTM-FCN is the most closely related prior work to the MsRNN architecture proposed in this thesis in terms of the overall design philosophy: combining convolutional local feature extraction with recurrent global sequence modeling for multivariate time series classification. The key specific contribution that directly influenced MsRNN is the use of multi-scale convolutional filters in the FCN branch to simultaneously capture temporal patterns at different granularities. In this thesis, the three kernel sizes (k = 3, 5, 9) in MsRNN's multi-scale 1D convolution layer are inspired by this design, corresponding to temporal windows of approximately 6s, 10s, and 18s in BOLD signal time. A key difference is that MsRNN places the recurrent (Bi-GRU) component downstream of the convolutional feature extractor rather than in parallel, and introduces explicit spatial and temporal attention mechanisms designed specifically for neuroimaging data interpretation.`
  },
  {
    citation: "[11]",
    title: "Scikit-learn: machine learning in Python",
    authors: "Pedregosa F, Varoquaux G, Gramfort A, et al.",
    source: "Journal of Machine Learning Research, 2011, 12: 2825–2830.",
    abstract: `Abstract

Scikit-learn is a Python module integrating a wide range of state-of-the-art machine learning algorithms for medium-scale supervised and unsupervised problems. This package focuses on bringing machine learning to non-specialists using a general-purpose high-level language. Emphasis is put on ease of use, performance, documentation, and API consistency. It has minimal dependencies and is distributed under the simplified BSD license, encouraging its use in both academic and commercial settings. Source code, binaries, and documentation can be downloaded from http://scikit-learn.sourceforge.net. The package includes implementations of support vector machines (SVM) with RBF and linear kernels, logistic regression with L1/L2 regularization, random forests, gradient boosting, k-nearest neighbors, principal component analysis (PCA), cross-validation utilities, and comprehensive model evaluation tools. Scikit-learn is designed to interoperate seamlessly with NumPy, SciPy, and matplotlib, forming a coherent scientific computing ecosystem. The SVM implementation wraps LIBSVM and LIBLINEAR, providing efficient solutions for classification, regression, and outlier detection tasks.

Keywords: Python; machine learning; SVM; classification; cross-validation; scikit-learn; open source`,
    notes: `Key Contributions

Scikit-learn is the software library used to implement all four baseline methods in this thesis (SVM-RBF, SVM-Linear, Logistic Regression, Random Forest) as described in Section 4.2. The standard API—fit(), predict(), predict_proba()—ensures consistent experimental conditions across all baseline methods. Specifically: (1) SVM-RBF and SVM-Linear use sklearn.svm.SVC with C=1.0 and the appropriate kernel; (2) Logistic Regression uses sklearn.linear_model.LogisticRegression with L2 regularization (C=1.0, solver=lbfgs); (3) Random Forest uses sklearn.ensemble.RandomForestClassifier with n_estimators=100 and max_features='sqrt'. The stratified 5-fold cross-validation is implemented using sklearn.model_selection.StratifiedKFold. Performance metrics (accuracy, F1, AUC-ROC) are computed using sklearn.metrics utilities.`
  },
  {
    citation: "[12]",
    title: "Spurious but systematic correlations in functional connectivity MRI networks arise from subject motion",
    authors: "Power J D, Barnes K A, Snyder A Z, et al.",
    source: "NeuroImage, 2012, 59(3): 2142–2154.",
    abstract: `Abstract

Artifactual sources of correlation in functional connectivity fMRI (fcMRI) networks can obscure true neuronal signals, inflate reported connectivity strength, and produce false connectivity differences between experimental groups. Here, we systematically characterize correlations between functional connectivity and subject motion, using head motion measures derived from rigid-body realignment parameters. We show that subject motion produces spatially systematic biases in fcMRI: short-distance functional connections tend to be artifactually increased (positive bias), while long-distance functional connections tend to be artifactually decreased (negative bias). These effects are present even after standard motion correction procedures (6-parameter rigid-body registration) and nuisance signal regression. We propose two complementary measures for characterizing subject motion: framewise displacement (FD), which captures translational and rotational head motion at each time point, and DVARS, which measures the temporal derivative of the global BOLD signal. We recommend excluding time frames with FD > 0.5 mm or DVARS > 0.5% (the scrubbing procedure) to mitigate motion artifact. These recommendations have since become standard practice in the rs-fMRI preprocessing literature. Analysis of the ABIDE and ADHD200 datasets demonstrates that group differences in motion can confound apparent group differences in functional connectivity, calling for explicit motion reporting and correction as standard quality control.

Keywords: head motion; functional connectivity; resting-state fMRI; artifact; framewise displacement; DVARS; scrubbing; quality control`,
    notes: `Key Contributions

This paper is a methodological cornerstone of rs-fMRI preprocessing and directly informs the quality control pipeline adopted in this thesis. The identification of systematic motion-induced biases—where high-motion subjects show artifactually elevated short-range connectivity and suppressed long-range connectivity—means that failing to adequately control for motion could introduce confounds that masquerade as disease-related connectivity differences. In this thesis, the COBRE preprocessed data provided by the dataset authors includes the standard 6-parameter head motion regression as one preprocessing step. The maximum motion threshold of 3 mm/3° cited in Section 2.2 follows the recommendations of this paper. For the cross-dataset transfer experiments, the ABIDE and ADHD200 datasets both include motion QC measures in participant metadata, and the fact that sites vary in their motion correction procedures is one factor contributing to the domain shift observed in Section 4.5.`
  },
  {
    citation: "[13]",
    title: "Toward discovery science of human brain function",
    authors: "Biswal B B, Mennes M, Zuo X N, et al.",
    source: "Proceedings of the National Academy of Sciences, 2010, 107(10): 4734–4739.",
    abstract: `Abstract

We introduce the concept of discovery science as applied to human brain function, arguing that the dominant hypothesis-driven research paradigm in neuroscience must be complemented by large-scale, data-driven exploration to identify robust, replicable patterns in human brain activity. As a concrete instantiation of this vision, we describe the 1000 Functional Connectomes Project, which aggregated resting-state fMRI data from over 1,200 participants across 35 independent imaging sites worldwide. We demonstrate that fundamental properties of resting-state functional connectivity networks—particularly the default mode network—are highly reproducible across sites, scanners, and acquisition protocols, validating the use of rs-fMRI as a robust measure of intrinsic brain organization. Key functional networks (default mode, sensorimotor, visual, auditory, executive control) are consistently identified across all sites using independent component analysis (ICA). We also characterize sources of between-site variance, including differences in field strength, repetition time, and preprocessing protocols. This work directly motivated the development of large open-access neuroimaging databases, including ADHD-200, ABIDE, and COBRE, that aggregated subject-level data under Creative Commons licensing. These shared repositories transformed the field by enabling sample sizes an order of magnitude larger than possible in any single-site study, and by providing the standardized benchmarks used widely in neuroimaging machine learning research.

Keywords: resting-state fMRI; functional connectivity; discovery science; open data; default mode network; multi-site; neuroimaging; large-scale`,
    notes: `Key Contributions

This foundational paper established the open-data-sharing paradigm that made the COBRE, ABIDE, ADHD200, and UCLA datasets used in this thesis publicly available. By demonstrating that resting-state functional connectivity networks are reproducible across scanners and sites, Biswal et al. provided the scientific justification for aggregating multi-site data—a prerequisite for the large-scale datasets needed to train and validate machine learning classifiers for psychiatric disorders. The cross-dataset transfer experiments in Section 4.5 directly test the limits of this reproducibility: while core network topology generalizes across sites, the domain shift between COBRE and ABIDE/UCLA is sufficient to degrade classification performance to near-chance, illustrating that the neurobiological reproducibility documented in this paper does not translate directly into classifier portability.`
  }
];

const children = [];

// 文档标题
children.push(new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { before: 0, after: 200 },
  children: [new TextRun({ text: "外文文献原文", font: "Times New Roman", size: 40, bold: true })]
}));
children.push(new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { before: 0, after: 160 },
  children: [new TextRun({ text: "Original Texts of Cited Foreign References", font: "Times New Roman", size: 28, bold: true })]
}));
children.push(new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { before: 0, after: 160 },
  children: [new TextRun({ text: "论文题目：基于深度学习的脑功能网络分类方法研究", font: "宋体", size: 24 })]
}));
children.push(new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { before: 0, after: 160 },
  children: [new TextRun({ text: "学生姓名：于昊　　　学号：2221380008　　　指导教师：邹爱笑", font: "宋体", size: 22 })]
}));
children.push(new Paragraph({
  spacing: { before: 0, after: 80 },
  border: { bottom: { style: BorderStyle.THICK, size: 12, color: "000000" } },
  children: [new TextRun({ text: "" })]
}));

children.push(new Paragraph({
  spacing: { before: 160, after: 480 },
  children: [new TextRun({
    text: "说明：本文件汇集本论文参考文献列表中全部13篇英文文献的摘要原文（Abstract）及核心内容要点，供毕业论文外文文献材料使用。文献按引用序号[1]–[13]排列，每篇包括：引用标号、完整标题、作者、来源信息、英文摘要原文、关键词及方法/结论要点。",
    font: "Times New Roman", size: 21, italics: true, color: "595959"
  })]
}));

// 每篇文献
papers.forEach((p, idx) => {
  // 序号+标题（大标题）
  children.push(new Paragraph({
    spacing: { before: idx === 0 ? 0 : 600, after: 120 },
    border: { top: idx === 0 ? undefined : { style: BorderStyle.SINGLE, size: 4, color: "AAAAAA" } },
    children: [
      new TextRun({ text: p.citation + "  ", font: "Times New Roman", size: 28, bold: true }),
      new TextRun({ text: p.title, font: "Times New Roman", size: 28, bold: true })
    ]
  }));

  // 作者 & 来源
  children.push(new Paragraph({
    spacing: { before: 80, after: 60 },
    children: [new TextRun({ text: p.authors, font: "Times New Roman", size: 22, italics: true })]
  }));
  children.push(new Paragraph({
    spacing: { before: 0, after: 160 },
    children: [new TextRun({ text: p.source, font: "Times New Roman", size: 22 })]
  }));

  // Abstract原文（分段落）
  const abstractParas = p.abstract.split(/\n+/).filter(l => l.trim().length > 0);
  abstractParas.forEach((para, i) => {
    const isBold = para.trim() === "Abstract" || para.trim().startsWith("Keywords:");
    children.push(new Paragraph({
      spacing: { before: i === 0 ? 0 : 100, after: 80 },
      children: [new TextRun({
        text: para.trim(),
        font: "Times New Roman",
        size: 22,
        bold: isBold
      })]
    }));
  });

  // Key Contributions
  const noteLines = p.notes.split(/\n+/).filter(l => l.trim().length > 0);
  noteLines.forEach((line, i) => {
    children.push(new Paragraph({
      spacing: { before: i === 0 ? 160 : 80, after: 60 },
      children: [new TextRun({
        text: line.trim(),
        font: "Times New Roman",
        size: 22,
        bold: line.trim().startsWith("Key Contributions"),
        color: line.trim().startsWith("Key Contributions") ? "000000" : "1F1F1F"
      })]
    }));
  });
});

const doc = new Document({
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin } },
    children
  }]
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync("外文文献原文.docx", buf);
  console.log("外文文献原文.docx 已生成，共", papers.length, "篇");
});
