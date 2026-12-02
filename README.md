# SmartDoc

SmartDoc range tes documents tout seul et te permet de leur poser des questions.

Tu importes un fichier, l'application comprend de quoi il parle et le place dans la bonne catégorie (factures, contrats, comptes rendus...). Ensuite, un chatbot répond à tes questions à partir de ces documents et indique d'où vient chaque information.

Tout tourne en local : les documents et les questions ne partent vers aucune API externe.

## Ce que fait l'application

- **Classement automatique** des fichiers `.txt`, `.md`, `.pdf` et `.docx`, avec création d'une nouvelle catégorie quand aucune ne convient.
- **Chatbot sur tes documents**, avec réponses en streaming et sources citées.
- **Historique des conversations**, pour reprendre une discussion et poser des questions de suivi.
- **Gestion du classement** : corriger la catégorie d'un document, renommer ou supprimer une catégorie.
- **Détection des doublons** quand le même fichier est importé deux fois.
- **Comptes séparés** : chaque utilisateur a ses propres documents, son index et ses conversations.

## Comment ça marche

**Le classement** passe par plusieurs étapes, de la moins coûteuse à la plus coûteuse. SmartDoc cherche d'abord un document quasi identique, puis applique des règles sur les types courants (facture, contrat, CV...). Sinon, il compare le document aux catégories existantes avec des embeddings. Le LLM n'intervient que si rien ne correspond, pour proposer un nom de catégorie.

**Les réponses** reposent sur un RAG enrichi d'un graphe de connaissances (GraphRAG). À l'import, le modèle extrait les entités et leurs relations. Quand tu poses une question, la recherche vectorielle trouve les passages proches, puis le graphe ajoute ceux qui parlent des mêmes entités, même s'ils sont dans une autre catégorie.

```
Document ──> extraction du texte ──> classement ──> découpage + embeddings
                                                 └─> graphe d'entités (SQLite)

Question ──> recherche vectorielle + graphe ──> Qwen 2.5 ──> réponse sourcée
```

## Stack

| Partie | Outils |
| --- | --- |
| Interface | Streamlit |
| LLM local | Ollama avec `qwen2.5:3b` |
| Embeddings | Sentence Transformers (`paraphrase-multilingual-mpnet-base-v2`) |
| Données | SQLite et fichiers locaux |
| Authentification | bcrypt, session en cookie `HttpOnly` |
| Déploiement | Docker Compose, Nginx |

## Lancer le projet

Il faut seulement [Docker](https://www.docker.com/). Le modèle est téléchargé au premier lancement, qui peut donc prendre un moment.

```bash
git clone https://github.com/Mamme46/SmartDoc.git
cd SmartDoc
docker compose up --build
```

L'application est ensuite disponible sur <http://localhost:8501>.

Si tu la places derrière du HTTPS, active l'attribut `Secure` du cookie de session en définissant `SMARTDOC_COOKIE_SECURE=true`.

## Tes données

Les comptes et les conversations sont dans `smartdoc.db`, les documents dans `app/data/users/`. Ces deux emplacements sont ignorés par Git et restent sur ta machine quand les conteneurs sont supprimés. Pour faire une sauvegarde, arrête l'application et copie-les **ensemble**.

> `docker compose down -v` supprime les volumes Docker, dont les modèles téléchargés. Utilise plutôt `docker compose down`.
