import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM, Trainer, TrainingArguments, DataCollatorForLanguageModeling
from datasets import Dataset
import os

# Chargement du corpus Nghomala
with open("/kaggle/input/corpus/Text_Nghomala.txt", "r", encoding="utf-8") as f:
    corpus_lines = f.readlines()

# Création du dataset HuggingFace
dataset = Dataset.from_dict({"text": corpus_lines})

# Modèles et leurs alias
models = {
    'xlmr': 'xlm-roberta-base',
    'mbert': 'bert-base-multilingual-cased',
    'rembert': 'google/rembert',
    'camembert': 'camembert-base',
    'flaubert': 'flaubert/flaubert_base_cased',
    'afriberta': 'castorini/afriberta_large'
}

# Dossier de sortie
os.makedirs("embeddings_vec", exist_ok=True)

# Boucle de fine-tuning et extraction des embeddings
for shortname, model_name in models.items():
    print(f"\n Traitement du modèle : {model_name} ({shortname})")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(model_name)

    # 🧪 Tokenisation
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            padding='max_length',
            max_length=128,
            return_tensors=None
        )

    tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["text"])

    #  Arguments d'entraînement
    training_args = TrainingArguments(
        output_dir=f"./checkpoints/{shortname}",
        per_device_train_batch_size=8,
        num_train_epochs=1,
        logging_steps=10,
        save_steps=1000,
        save_total_limit=1,
        remove_unused_columns=False,
        report_to="none"
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=True)

    #  Entraînement
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    trainer.train()

    #  Extraction des embeddings uniquement pour les tokens présents dans Text_Nghomala.txt
    print(" Extraction des tokens uniques du corpus...")
    token_set = set()
    for line in corpus_lines:
        tokens = tokenizer.tokenize(line.strip())
        token_set.update(tokens)

    token_list = list(token_set)
    token_ids = tokenizer.convert_tokens_to_ids(token_list)

    model.eval()
    with torch.no_grad():
        input_tensor = torch.tensor(token_ids).to(model.device)
        selected_embeddings = model.get_input_embeddings()(input_tensor)

    # Sauvegarde au format .vec
    filename = f"embeddings_vec/ngh_{shortname}.vec"
    with open(filename, "w", encoding="utf-8") as fvec:
        fvec.write(f"{len(token_list)} {selected_embeddings.shape[1]}\n")
        for token, emb in zip(token_list, selected_embeddings.cpu().numpy()):
            emb_str = " ".join(map(str, emb))
            fvec.write(f"{token} {emb_str}\n")

    print(f"Embeddings filtrés sauvegardés dans : {filename}")
