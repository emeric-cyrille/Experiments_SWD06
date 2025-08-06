import os
import torch
import zipfile
from transformers import AutoTokenizer, AutoModel

# 🔤 Dictionnaire de correspondance nom de fichier -> code langue
column_to_lang = {
    'text_french': 'fr',
    'text_nghomala': 'ngh',
    'text_english': 'en',
    'text_yemba': 'yem',
    'text_fulfube': 'ful',
    'text_ewondo': 'ewo',
    'text_wolof': 'wol',
    'text_bana': 'ban',
    'text_bafia': 'baf',
    'text_lamnso': 'lam'
}

# 📁 Répertoire contenant les fichiers textes
data_dir = "/kaggle/input/corpus"
all_files = sorted([f for f in os.listdir(data_dir) if f.startswith("Text_") and f.endswith(".txt")])

# 🧠 Modèles multilingues à utiliser
models = {
    'xlmr': 'xlm-roberta-base',
    'mbert': 'bert-base-multilingual-cased',
    'rembert': 'google/rembert',
    'camembert': 'camembert-base',
    'flaubert': 'flaubert/flaubert_base_cased',
    'afriberta': 'castorini/afriberta_large'
}

# 📂 Créer le dossier de sortie si nécessaire
output_dir = "embeddings_vec"
os.makedirs(output_dir, exist_ok=True)

# 🔁 Boucle sur chaque fichier de langue
for file in all_files:
    base_name = file.replace("Text_", "").replace(".txt", "").lower()
    lang_code = column_to_lang.get(f"text_{base_name}", None)

    if lang_code is None:
        print(f"⚠️ Langue inconnue pour fichier {file}, sautée.")
        continue

    file_path = os.path.join(data_dir, file)
    print(f"\n📄 Traitement du fichier : {file} → langue = {lang_code}")

    with open(file_path, "r", encoding="utf-8") as f:
        corpus_lines = f.readlines()

    for shortname, model_name in models.items():
        print(f"   🔄 Modèle : {model_name} ({shortname})")

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name).eval().cuda()

        token_set = set()
        for line in corpus_lines:
            tokens = tokenizer.tokenize(line.strip())
            token_set.update(tokens)

        token_list = list(token_set)
        token_ids = tokenizer.convert_tokens_to_ids(token_list)
        input_tensor = torch.tensor(token_ids).to(model.device)

        with torch.no_grad():
            embeddings = model.get_input_embeddings()(input_tensor)

        output_file = os.path.join(output_dir, f"{lang_code}_{shortname}.vec")
        with open(output_file, "w", encoding="utf-8") as fvec:
            fvec.write(f"{len(token_list)} {embeddings.shape[1]}\n")
            for token, emb in zip(token_list, embeddings.cpu().numpy()):
                emb_str = " ".join(map(str, emb))
                fvec.write(f"{token} {emb_str}\n")

        print(f"   ✅ Embeddings sauvegardés dans : {output_file}")

# 📦 Compression du dossier `embeddings_vec` en fichier zip
zip_path = "embeddings_vec.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
    for root, dirs, files in os.walk(output_dir):
        for file in files:
            filepath = os.path.join(root, file)
            arcname = os.path.relpath(filepath, output_dir)
            zipf.write(filepath, arcname)

print(f"\n✅ Tous les fichiers ont été compressés dans : {zip_path}")
