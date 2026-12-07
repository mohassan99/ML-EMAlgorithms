# EM Algorithm: Topic Modeling and Image Segmentation

The Expectation-Maximization (EM) algorithm implemented from scratch in Python/NumPy for two problems: a multinomial mixture topic model over a document-word count matrix, and a Gaussian mixture model (GMM) for segmenting images by pixel color.

**[Topic Model Notebook](EMTopicModel.ipynb)** · **[Segmentation Notebook](EMSegmentation.ipynb)** · Part of [Machine-Learning-in-Python](https://github.com/mohassan99/Machine-Learning-in-Python)

Notebook outputs are cleared and the datasets and images are not included, so the notebooks will not run end to end without supplying them.

---

## Topic model

Clusters 1,500 documents (the NIPS bag-of-words collection from the UCI repository, 12,419-word vocabulary) into 30 topics.

- **E-step:** log posterior probability of each topic for each document, normalized with `logsumexp`.
- **M-step:** topic-word probabilities re-estimated from posterior-weighted word counts (with a small epsilon for numerical stability), and topic priors from the average posterior.
- The notebook plots topic frequencies and tabulates the 10 highest-probability words per topic.

All computation is in log space to avoid underflow.

## Image segmentation

Fits a K-component GMM to pixel RGB values, then recolors each pixel with the mean of its most likely component. Images are segmented into 10, 20 and 50 segments.

- **E-step:** squared distances from each pixel to each component mean, converted to log responsibilities.
- **M-step:** updated mixing weights and component means (covariance fixed to the identity).
- Initialization uses random pixels or k-means.

---

## Skills demonstrated
`Python` · `NumPy` · `Expectation-Maximization` · `Topic Modeling` · `Gaussian Mixture Models` · `Unsupervised Learning` · `Numerical Stability`
