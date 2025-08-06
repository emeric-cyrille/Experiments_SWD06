# Installation des dépendances
!pip
install
torch
transformers
numpy
scipy
faiss - cpu
sacremoses

import os
import numpy as np
import torch
import glob
from collections import OrderedDict
import sys

print("🚀 CROSS-LINGUAL NGOMALAH - Génération embeddings enrichis")
print("=" * 60)

# Dictionnaire des codes langues et modèles
lang_codes = ['fr', 'en', 'yem', 'ful', 'ewo', 'wol', 'ban', 'baf', 'lam']
models = ['xlmr', 'mbert', 'rembert', 'camembert', 'flaubert', 'afriberta']

# Langue cible (ngomalah)
target_lang = 'ngh'  # Code pour ngomalah

print(f"🎯 Langue cible: {target_lang} (ngomalah)")
print(f"📂 Dossier source: embeddings_vec/")

# Création des dossiers de sortie
os.makedirs('embeddings_enrichis', exist_ok=True)

# Clone MUSE si nécessaire
if not os.path.exists('MUSE'):
    print("📥 Clone de MUSE...")
    !git
    clone
    https: // github.com / facebookresearch / MUSE.git
    !sed - i
    's/inspect.getargspec/inspect.getfullargspec/g'
    MUSE / src / utils.py

# Configuration MUSE
sys.path.append('MUSE')
from MUSE.src.utils import *
from MUSE.src.models import build_model
from MUSE.src.trainer import Trainer


def extract_model_and_lang_from_filename(filename):
    """Extrait le modèle et la langue depuis le nom de fichier - VERSION CORRIGÉE"""
    # Retire l'extension .vec
    basename = filename.replace('.vec', '')

    # Pattern principal pour vos fichiers: LANG_MODEL.vec
    parts = basename.split('_')
    if len(parts) >= 2:
        lang = parts[0]  # Première partie = langue
        model = parts[1]  # Deuxième partie = modèle

        # Vérifie si la langue et le modèle sont valides
        valid_langs = lang_codes + [target_lang]
        if lang in valid_langs and model in models:
            return model, lang

    # Fallback: essaie d'autres patterns si le principal échoue
    patterns = [
        # Pattern inversé: MODEL_LANG
        lambda x: (x.split('_')[-1], x.split('_')[-2]) if len(x.split('_')) >= 2 else (None, None),
        # Pattern avec tirets: LANG-MODEL
        lambda x: (x.split('-')[1], x.split('-')[0]) if len(x.split('-')) >= 2 else (None, None),
        # Pattern avec tirets inversé: MODEL-LANG
        lambda x: (x.split('-')[-1], x.split('-')[-2]) if len(x.split('-')) >= 2 else (None, None),
    ]

    for pattern in patterns:
        try:
            model, lang = pattern(basename)
            valid_langs = lang_codes + [target_lang]
            if model and lang and model in models and lang in valid_langs:
                return model, lang
        except:
            continue

    return None, None


def get_embedding_dimension(filepath):
    """Récupère la dimension des embeddings depuis le header"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            header = f.readline().strip().split()
            return int(header[1]) if len(header) > 1 else 768
    except:
        return 768


def run_muse_alignment(src_file, tgt_file, output_dir, exp_name):
    """Exécute l'alignement MUSE entre deux fichiers"""

    class SimpleParams:
        def __init__(self, src_emb, tgt_emb, emb_dim, exp_name, exp_path):
            self.src_lang = 'src'
            self.tgt_lang = 'tgt'
            self.src_emb = src_emb
            self.tgt_emb = tgt_emb
            self.emb_dim = emb_dim
            self.max_vocab = 10000
            self.dis_most_frequent = min(100, emb_dim // 10)
            self.n_refinement = 3
            self.export = 'txt'
            self.exp_name = exp_name
            self.exp_path = exp_path
            self.adversarial = True
            self.n_epochs = 2
            self.epoch_size = 1000
            self.batch_size = 32
            self.map_optimizer = 'sgd,lr=0.1'
            self.dis_optimizer = 'sgd,lr=0.1'
            self.lr_decay = 0.98
            self.lr_shrink = 0.5
            self.min_lr = 1e-6
            self.map_beta = 0.001
            self.map_id_init = True
            self.dis_lambda = 1
            self.dis_steps = 5
            self.dis_hid_dim = 2048
            self.dis_layers = 2
            self.dis_dropout = 0.0
            self.dis_input_dropout = 0.1
            self.dis_clip_weights = 0
            self.dis_smooth = 0.1
            self.dico_build = 'S2T'
            self.dico_max_rank = 15000
            self.dico_max_size = 0
            self.dico_min_size = 0
            self.dico_threshold = 0
            self.dico_method = 'csls_knn_10'
            self.normalize_embeddings = ''
            self.cuda = torch.cuda.is_available()
            self.seed = -1
            self.verbose = 1

    try:
        # Détection de la dimension
        emb_dim = get_embedding_dimension(src_file)

        # Configuration des paramètres
        params = SimpleParams(src_file, tgt_file, emb_dim, exp_name, output_dir)
        os.makedirs(output_dir, exist_ok=True)

        # Construction et entraînement du modèle
        src_emb, tgt_emb, mapping, discriminator = build_model(params, True)
        trainer = Trainer(src_emb, tgt_emb, mapping, discriminator, params)

        # Entraînement adversarial simplifié
        for epoch in range(params.n_epochs):
            stats = OrderedDict({"DIS_COSTS": []})
            for n_iter in range(0, params.epoch_size, params.batch_size):
                for _ in range(params.dis_steps):
                    trainer.dis_step(stats)
                trainer.mapping_step(stats)

        # Raffinement Procrustes
        for refine_iter in range(params.n_refinement):
            trainer.build_dictionary()
            trainer.procrustes()

        # Extraction des embeddings alignés
        src_embeddings = trainer.src_emb.weight.data.cpu().numpy()
        tgt_embeddings = trainer.tgt_emb.weight.data.cpu().numpy()

        # Application de la transformation
        if hasattr(trainer.mapping, 'weight'):
            W = trainer.mapping.weight.data.cpu().numpy()
            src_embeddings_aligned = np.dot(src_embeddings, W.T)
        else:
            src_embeddings_aligned = src_embeddings

        return src_embeddings_aligned, tgt_embeddings, trainer

    except Exception as e:
        print(f"❌ Erreur lors de l'alignement: {e}")
        return None, None, None


def save_enriched_embeddings(embeddings, words, output_file):
    """Sauvegarde les embeddings enrichis au format .vec"""
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(f"{len(words)} {embeddings.shape[1]}\n")
        for i, word in enumerate(words):
            if i < embeddings.shape[0]:
                vector_str = ' '.join([f"{x:.6f}" for x in embeddings[i]])
                f.write(f"{word} {vector_str}\n")


def load_words_from_vec(filepath):
    """Charge la liste des mots depuis un fichier .vec"""
    words = []
    with open(filepath, 'r', encoding='utf-8') as f:
        f.readline()  # Skip header
        for line in f:
            if line.strip():
                words.append(line.split()[0])
    return words


# DIAGNOSTIC: Analyse des fichiers .vec
print("\n🔍 DIAGNOSTIC - Analyse des noms de fichiers:")
print("-" * 50)

vec_files = glob.glob('embeddings_vec/*.vec')
print(f"📁 {len(vec_files)} fichiers .vec trouvés")

# Affichage des premiers fichiers pour diagnostic
print("\n📋 Échantillon des fichiers trouvés:")
for i, vec_file in enumerate(vec_files[:10]):  # Affiche les 10 premiers
    filename = os.path.basename(vec_file)
    model, lang = extract_model_and_lang_from_filename(filename)
    print(f"  {i + 1:2d}. {filename}")
    print(f"      → Modèle détecté: {model}, Langue détectée: {lang}")

if len(vec_files) > 10:
    print(f"  ... et {len(vec_files) - 10} autres fichiers")

# Groupement par modèle
model_files = {}
ngomalah_files = {}
unrecognized_files = []

for vec_file in vec_files:
    filename = os.path.basename(vec_file)
    model, lang = extract_model_and_lang_from_filename(filename)

    if model and lang:
        if lang == target_lang:
            # Fichier ngomalah (langue cible)
            if model not in ngomalah_files:
                ngomalah_files[model] = []
            ngomalah_files[model].append(vec_file)
        else:
            # Fichier source
            if model not in model_files:
                model_files[model] = []
            model_files[model].append((vec_file, lang))
    else:
        unrecognized_files.append(filename)

print(f"\n📊 RÉSULTATS DU PARSING:")
print(f"🎯 Fichiers ngomalah trouvés: {len(ngomalah_files)} modèles")
for model, files in ngomalah_files.items():
    print(f"   - {model}: {len(files)} fichier(s)")

print(f"📚 Fichiers sources trouvés: {len(model_files)} modèles")
for model, files in model_files.items():
    langs = [lang for _, lang in files]
    print(f"   - {model}: {len(files)} fichier(s) ({', '.join(set(langs))})")

if unrecognized_files:
    print(f"\n⚠️  Fichiers non reconnus ({len(unrecognized_files)}):")
    for filename in unrecognized_files[:5]:  # Affiche les 5 premiers
        print(f"   - {filename}")
    if len(unrecognized_files) > 5:
        print(f"   ... et {len(unrecognized_files) - 5} autres")

# Si aucun fichier ngomalah n'est trouvé, proposer une solution
if len(ngomalah_files) == 0:
    print(f"\n🚨 PROBLÈME DÉTECTÉ: Aucun fichier ngomalah (code '{target_lang}') trouvé!")
    print("\n💡 SOLUTIONS POSSIBLES:")
    print("1. Vérifiez que vos fichiers ngomalah contiennent bien 'ngh' dans leur nom")
    print("2. Modifiez la variable 'target_lang' si le code est différent")
    print("3. Renommez vos fichiers ngomalah selon le pattern: MODEL_ngh.vec")

    # Recherche de fichiers potentiellement ngomalah
    potential_ngh = []
    for filename in unrecognized_files:
        if any(keyword in filename.lower() for keyword in ['ngomalah', 'ngh', 'ngom']):
            potential_ngh.append(filename)

    if potential_ngh:
        print(f"\n🔍 Fichiers potentiellement ngomalah détectés:")
        for filename in potential_ngh:
            print(f"   - {filename}")
        print("   → Vérifiez et renommez ces fichiers si nécessaire")

# Traitement cross-lingual pour chaque modèle (seulement si des fichiers ngomalah sont trouvés)
total_processed = 0

if len(ngomalah_files) > 0:
    for model in models:
        if model in ngomalah_files and model in model_files:
            print(f"\n🔄 Traitement modèle: {model.upper()}")
            print("-" * 40)

            # Fichier ngomalah pour ce modèle
            ngh_file = ngomalah_files[model][0]  # Premier fichier ngomalah du modèle
            print(f"🎯 Fichier ngomalah: {os.path.basename(ngh_file)}")

            # Alignement avec chaque langue source du même modèle
            for src_file, src_lang in model_files[model]:
                print(f"  ↔️  Alignement {src_lang} → ngomalah...")

                # Nom du fichier de sortie: ngh_model_srclang.vec
                output_filename = f"ngh_{model}_{src_lang}.vec"
                output_path = os.path.join('embeddings_enrichis', output_filename)

                # Copie des fichiers vers MUSE/data
                !mkdir - p
                MUSE / data
                !cp
                "{src_file}"
                MUSE / data / src.vec
                !cp
                "{ngh_file}"
                MUSE / data / tgt.vec

                # Alignement MUSE
                os.chdir('MUSE')
                aligned_src, aligned_tgt, trainer = run_muse_alignment(
                    'data/src.vec',
                    'data/tgt.vec',
                    f'dumped/{model}_{src_lang}',
                    f'{model}_{src_lang}_to_ngh'
                )
                os.chdir('..')

                if aligned_src is not None:
                    # Chargement des mots ngomalah
                    ngh_words = load_words_from_vec(ngh_file)

                    # Sauvegarde des embeddings ngomalah enrichis
                    save_enriched_embeddings(aligned_tgt, ngh_words, output_path)

                    print(f"    ✅ Sauvé: {output_filename}")
                    total_processed += 1
                else:
                    print(f"    ❌ Échec pour {src_lang}")

print(f"\n🎉 TERMINÉ!")
print(f"📊 {total_processed} alignements cross-linguaux réalisés")
print(f"📁 Embeddings enrichis ngomalah dans: embeddings_enrichis/")
print(f"📝 Nomenclature: ngh_MODEL_LANGUESOURCE.vec")

# Affichage des fichiers générés
enriched_files = glob.glob('embeddings_enrichis/ngh_*.vec')
if enriched_files:
    print(f"\n📋 Fichiers générés ({len(enriched_files)}):")
    for f in sorted(enriched_files):
        filename = os.path.basename(f)
        size_kb = os.path.getsize(f) / 1024
        print(f"  📄 {filename} ({size_kb:.1f} KB)")
else:
    print("\n⚠️  Aucun fichier enrichi généré")
    if len(ngomalah_files) == 0:
        print("   → Cause principale: Aucun fichier ngomalah détecté")
        print("   → Solution: Vérifiez les noms de vos fichiers et le code langue")