# 🛡️ Système Anti-Triche Multi-Agents avec IA

![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)
![Django](https://img.shields.io/badge/Django-5.2.8-green.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-red.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

Système intelligent de surveillance d'examens utilisant une architecture multi-agents et l'intelligence artificielle (Pattern ReAct + LLM).

## 🎯 Fonctionnalités

- ✅ **5 Agents Intelligents** - Analyse complète et coordonnée
- ✅ **IA Contextuelle** - Décision finale via LLM (Llama 3.3 70B)
- ✅ **Pattern ReAct** - Raisonnement, Action, Observation
- ✅ **Temps Réel** - Détection instantanée des comportements suspects
- ✅ **Dashboard Complet** - Visualisation et historique
- ✅ **Preuves Visuelles** - Capture automatique des alertes

## 🤖 Agents du Système

| Agent | Responsabilité | Technologie |
|-------|----------------|-------------|
| 👤 **FaceDetectionAgent** | Détection du nombre de visages | OpenCV Haar Cascades |
| 👁️ **GazeTrackingAgent** | Suivi de la direction du regard | Analyse positionnelle |
| 📱 **ObjectDetectionAgent** | Détection d'objets suspects | Détection par couleur HSV |
| 🧠 **BehaviorAgent** | Analyse comportementale temporelle | Historique de frames |
| 🤖 **LLMReActAgent** | Analyse contextuelle et décision | Groq API (Llama 3.3) |

## 🚀 Installation Rapide

### Prérequis

- Python 3.12+
- WAMP Server (MySQL)
- Webcam
- Compte Groq (gratuit)

### Étapes

```bash
# 1. Cloner le projet
git clone [votre-repo]
cd anti_cheat_ai

# 2. Créer environnement virtuel
python -m venv .venv
.venv\Scripts\activate

# 3. Installer dépendances
pip install -r requirements.txt

# 4. Créer la base de données
# Dans phpMyAdmin: CREATE DATABASE anti_cheat_db;

# 5. Configurer .env
echo "GROQ_API_KEY=gsk_votre_cle" > .env

# 6. Migrations
python manage.py migrate

# 7. Créer superuser
python manage.py createsuperuser

# 8. Lancer
python manage.py runserver
```

## 📦 requirements.txt

```
Django==5.2.8
opencv-python==4.10.0.84
numpy==1.26.4
mysqlclient==2.2.4
python-dotenv==1.0.1
groq==0.9.0
Pillow==10.3.0
```

## 🔑 Configuration

### 1. Base de Données MySQL

Dans `settings.py` :
```python
DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.mysql',
        'NAME': 'anti_cheat_db',
        'USER': 'root',
        'PASSWORD': '',
        'HOST': 'localhost',
        'PORT': '3306',
    }
}
```

### 2. Clé API Groq (Gratuite)

1. Créer compte : https://console.groq.com
2. Générer API Key
3. Créer fichier `.env` :
```
GROQ_API_KEY=gsk_votre_cle_ici
```

## 💻 Utilisation

### Interfaces Web

| URL | Description |
|-----|-------------|
| `http://127.0.0.1:8000/camera/` | 📹 Monitoring en direct |
| `http://127.0.0.1:8000/dashboard/` | 📊 Dashboard administrateur |
| `http://127.0.0.1:8000/admin/` | ⚙️ Django Admin |

### Démarrage d'une Session

1. Ouvrir `/camera/`
2. Autoriser accès caméra
3. Le système analyse automatiquement toutes les 2 secondes
4. Voir les alertes en temps réel

### Consulter l'Historique

1. Ouvrir `/dashboard/`
2. Voir toutes les sessions
3. Cliquer "View Details" pour détails complets
4. Timeline avec images capturées

## 📊 Architecture

```
┌─────────────────────────────────────┐
│         Frontend (HTML/JS)          │
│   - Monitoring Interface             │
│   - Admin Dashboard                  │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│       Backend (Django REST)         │
│   - Session Management               │
│   - Alert Storage                    │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│     Multi-Agent System (AI)         │
│                                      │
│   ┌──────────────────────────┐      │
│   │  CoordinatorAgent        │      │
│   └────┬─────────────────────┘      │
│        │                             │
│   ┌────┴──┬──┬───┬───┬────┐        │
│   ▼       ▼  ▼   ▼   ▼    ▼        │
│  Face  Gaze Obj Beh LLM  ...       │
│   Det  Track Det Anl ReAct          │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│      Database (MySQL)               │
│   - ExamSession                      │
│   - Alert (with images)              │
└─────────────────────────────────────┘
```

## 🧪 Tests

### Scénarios de Test

1. **Situation Normale**
   - 1 visage, regard centré
   - Résultat : ✅ NO_CHEATING_DETECTED

2. **Absence**
   - 0 visage détecté
   - Résultat : ⚠️ NO_FACE_DETECTED

3. **Regard Détourné**
   - Regard à gauche/droite/haut/bas
   - Résultat : ⚠️ LOOKING_[DIRECTION]

4. **Plusieurs Personnes**
   - 2+ visages
   - Résultat : 🚨 MULTIPLE_FACES_DETECTED

5. **Objet Suspect**
   - Téléphone/livre visible
   - Résultat : 🚨 SUSPICIOUS_OBJECT_DETECTED

## 📈 Performances

| Métrique | Valeur |
|----------|--------|
| Temps d'analyse | ~0.5-1s par frame |
| Fréquence d'analyse | 30-60 frames/min |
| Précision détection | ~85-95% |
| Temps réponse LLM | ~1-2 secondes |
| Quota Groq gratuit | 14,400 req/jour |

## 🛠️ Technologies

### Backend
- **Django 5.2.8** - Framework web Python
- **OpenCV** - Computer vision
- **NumPy** - Calculs numériques
- **MySQL** - Base de données relationnelle

### AI/ML
- **Groq API** - Inférence LLM ultra-rapide
- **Llama 3.3 70B** - Large Language Model
- **OpenCV Haar Cascades** - Détection de features

### Frontend
- **HTML5/CSS3** - Interface moderne
- **JavaScript** - Logique client
- **WebRTC** - Capture vidéo

## 📁 Structure du Projet

```
anti_cheat_ai/
├── monitoring/
│   ├── agents/                 # Système multi-agents
│   │   ├── base_agent.py
│   │   ├── coordinator_agent.py
│   │   ├── face_detection_agent.py
│   │   ├── gaze_tracking_agent.py
│   │   ├── object_detection_agent.py
│   │   ├── behavior_agent.py
│   │   └── llm_react_agent.py
│   ├── templates/              # Templates HTML
│   ├── models.py               # Modèles DB
│   ├── views.py                # Vues Django
│   └── ai_engine.py            # Point d'entrée
├── media/alerts/               # Images capturées
├── .env                        # Variables d'env
├── manage.py
└── requirements.txt
```

## 🤝 Contribution

Les contributions sont bienvenues ! Pour contribuer :

1. Fork le projet
2. Créer une branche (`git checkout -b feature/AmazingFeature`)
3. Commit (`git commit -m 'Add AmazingFeature'`)
4. Push (`git push origin feature/AmazingFeature`)
5. Ouvrir une Pull Request

## 📝 License

Ce projet est sous licence MIT. Voir `LICENSE` pour plus de détails.

## 👨‍💻 Auteur

**[Votre Nom]**
- Email: votre.email@example.com
- GitHub: [boh-mid](https://github.com/boh-mid)
- LinkedIn: [ahmed samti](https://www.linkedin.com/in/ahmed-samti-3139992a4/)

## 🙏 Remerciements

- OpenCV pour la bibliothèque de computer vision
- Groq pour l'API gratuite
- Meta AI pour Llama 3.3
- Communauté Django

## 📞 Support

Pour toute question ou problème :
- Ouvrir une issue sur GitHub
- Email: ahmedsamti9@gmail.com


---

**⭐ Si ce projet vous a été utile, n'hésitez pas à lui donner une étoile !**