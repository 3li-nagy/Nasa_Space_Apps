# 🌌 A World Away: Hunting for Exoplanets with AI  

### 🪐 Machine Learning Model for Exoplanet Classification  

*A World Away* is a *machine learning project* built using the *LightGBM* algorithm to classify celestial observations into three distinct categories:

- 🪐 *Confirmed Exoplanet*  
- 🧩 *Candidate*  
- ❌ *False Positive*

By consolidating multiple NASA exoplanet datasets, this project constructs a refined dataset featuring only the most relevant astrophysical parameters — engineered through physics-based relationships to enhance model understanding and accuracy.  

---

## 🧠 Project Overview  

This project explores how *machine learning* can assist astrophysicists in classifying exoplanets using data-driven and physics-grounded insights.  
Feature relationships were derived from core astrophysical laws to ensure scientific consistency and real-world interpretability.  

### *Astrophysical Relationships Applied:*  
- ⚖ Kepler’s Third Law  
- 🌗 Transit Depth Relation  
- 🧭 Newton’s Law of Gravitation  
- 🌀 Orbital Inclination Relation  
- ☀ Equilibrium Temperature Relation  
- 🌞 Insolation Flux Relation  
- 🌍 Surface Gravity Relation  

---

## 📊 Data Preparation  

Data was sourced and merged from multiple *NASA missions* — including Kepler, K2, and TESS.  
After data cleaning and integration, a new *Excel dataset* was created, containing essential astrophysical features from all sources.  

Feature engineering was guided by astrophysical theory to ensure each variable contributed meaningfully to model performance and interpretability.  

---

## 🔬 Model Details  

- *Algorithm:* LightGBM (Gradient Boosting Framework)  
- *Task:* Multi-class Classification  
- *Frameworks:* lightgbm, pandas, numpy, scikit-learn  
- *Target Feature:* disposition  
  - Classes: Confirmed Exoplanet, Candidate, False Positive  

---

## 🧩 Model Input Features  

| Feature | Description |
|----------|-------------|
| pl_trandep | Transit depth of the planet |
| pl_tranmid | Midpoint of the planet’s transit |
| st_teff | Stellar effective temperature |
| st_logg | Stellar surface gravity (log g) |
| pl_trandur | Duration of the planet’s transit |
| pl_eqt | Planetary equilibrium temperature |
| st_mass | Mass of the host star |
| st_rad | Radius of the host star |
| pl_insol | Insolation flux received by the planet |
| pl_ratror | Ratio of planet to star radius |
| pl_rade | Planet radius (in Earth radii) |
| pl_orbper | Planet orbital period (days) |

---

## 🚀 Model Output  

The trained LightGBM model predicts the *classification* of each celestial object based on astrophysical features:  

| Prediction | Meaning |
|-------------|----------|
| 🪐 *Confirmed Exoplanet* | Verified planet beyond our solar system |
| 🧩 *Candidate* | Potential exoplanet requiring further confirmation |
| ❌ *False Positive* | Object misidentified as an exoplanet |

---

## 💡 Key Insights  

- Physics-informed feature engineering improved model interpretability and accuracy.  
- Combining data from multiple NASA missions created a robust, diverse dataset.  
- LightGBM provided strong performance with interpretable *feature importance* outputs.  

---

## ⚠ Model Development Status  

> ⚙ *This model is still under active development.*  
>  
> We acknowledge that *further improvements are needed* to enhance reliability and predictive power.  
>  
> Planned next steps:  
> - Extensive *feature engineering* for deeper astrophysical representation.  
> - Advanced *hyperparameter tuning* for improved training performance.  
> - Incorporation of new datasets to improve model generalization.  

---

## 🧠 Future Work  

- Integrate real-time data streams from *TESS mission updates*.  
- Explore *hybrid deep learning architectures* (e.g., LightGBM + Neural Networks).  
- Deploy an *interactive Streamlit web app* for researchers and enthusiasts.  

---

## 🛰 Acknowledgments  

*Data Sources:*  
- NASA Exoplanet Archive  
- Kepler, K2, and TESS Mission Databases  

*Developed by:* The AstroAgents Team  
🚀 Exploring worlds beyond our own.
