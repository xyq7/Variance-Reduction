from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.manifold import TSNE
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
import seaborn as sns
def process_json(file_path):
    sentences = []

    with open(file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)
        for entry in data.values():
            if entry["subject"] == "Image and Video Processing":
                sentences.append(entry["abstract"])
    
    return sentences

def process_jsonlines(file_path):
    id_set = set()
    sentences = []

    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            entry = json.loads(line)
            entry_id = entry["id"]
            if entry_id not in id_set and entry["subject"] == "Image and Video Processing":
                id_set.add(entry_id)
                sentences.append(entry["response"])
    
    return sentences

file_paths = {
    'real': './data/text/paper_arxiv.json',
    'subject': './data/text/paper_subject.json',
    'title': './data/text/paper_gen.json',
    'summary': './data/text/paper_summary.json',
    'polish': './data/text/paper_polish.json'
}


model = SentenceTransformer('bert-base-nli-mean-tokens')

# Process and encode sentences
real_sentences = process_json(file_paths['real'])
real_embeddings = model.encode(real_sentences)
for key, file_path in file_paths.items():
    if key != 'real':
        other_sentences = process_jsonlines(file_path)
        other_embeddings = model.encode(other_sentences)
mean_scores = {}
std_scores = {}

for key, file_path in file_paths.items():
    if key == 'real':
        sentences = process_json(file_path)
    else:
        sentences = process_jsonlines(file_path)
    sentence_embeddings = model.encode(sentences)
    similarity_scores = cosine_similarity(sentence_embeddings, sentence_embeddings)
    mean_similarity_scores = np.mean(similarity_scores, axis=1)
    mean_scores[key] = np.mean(mean_similarity_scores)
    std_scores[key] = np.std(mean_similarity_scores)


for key in file_paths.keys():
    print(f"{key.capitalize()} mean similarity score: {mean_scores[key]}")
    print(f"{key.capitalize()} standard deviation of similarity scores: {std_scores[key]}")


labels = list(file_paths.keys())
mean_values = [mean_scores[key] for key in labels]
std_values = [std_scores[key] for key in labels]

x = np.arange(len(labels))

fig, ax = plt.subplots()
ax.errorbar(x, mean_values, yerr=std_values, fmt='o', ecolor='black', capsize=10)
ax.set_ylabel('Semantic Similarity Scores')
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_title('Mean and Standard Deviation of Semantic Similarity Scores')
ax.yaxis.grid(True)

plt.tight_layout()
plt.savefig('text.png')