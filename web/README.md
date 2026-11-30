# Site FlexPark

Depuis la racine, avec l'environnement `flexpark` actif :

```bash
python scripts/pipeline.py
python -m http.server 8000 --directory web
```

Ouvrir http://localhost:8000. La commande produit les simulations, les ablations,
les figures, le tableau `data/analysis.html`, son CSV et un manifeste de provenance.
Les résultats de simulation ont une seule source active : `data/results.js`.
Voir le README principal pour les options et le protocole d'ablation.
Les fichiers sont mis à jour localement, sans push vers un hébergement distant.

La présentation conserve le template Academic Project Page, adapté de Nerfies,
et sa licence CC BY-SA 4.0 ; les crédits restent dans le pied de page.
