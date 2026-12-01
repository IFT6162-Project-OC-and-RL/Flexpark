# Site FlexPark

Depuis la racine, avec l'environnement `flexpark` actif :

```bash
python scripts/pipeline.py
python -m http.server 8000 --directory web
```

Ouvrir http://localhost:8000. La commande produit les simulations, les ablations,
les figures, le tableau `data/analysis.html`, son CSV et un manifeste de provenance.
`data/results.js` contient la campagne principale. La démo charge aussi
`data/price-stress.js` pour l’épisode « Prix d’achat extrêmes ». Les prix d’achat
y alternent entre 0,01 et 1,20 €/kWh toutes les heures, avec les tarifs de revente
et les arrivées du premier épisode. `python scripts/export_price_stress.py`
peut régénérer ce fichier à partir de la campagne sans relancer celle-ci.
Voir le README principal pour les options et le protocole d'ablation.
Les fichiers sont mis à jour localement, sans push vers un hébergement distant.

La présentation conserve le template Academic Project Page, adapté de Nerfies,
et sa licence CC BY-SA 4.0 ; les crédits restent dans le pied de page.
