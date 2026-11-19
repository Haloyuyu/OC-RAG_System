# Guide d'annotation

Fichier à remplir : `annotations.csv` (s'ouvre directement dans Excel). Il compte **144 lignes**, une par paire (requête, événement).

Pour chaque ligne, remplis :
- la colonne **`pertinence`**, avec **0**, **1** ou **2** ;
- la colonne **`commentaire`**, en option, dès que tu hésites. Ces commentaires servent à l'analyse.

## Contexte

- **Date de référence** : on se place le **vendredi 13 mars 2026**. « Ce week-end » désigne donc les 14 et 15 mars 2026, et « cet été » l'été 2026.
- **La colonne `attendu`** résume le thème et les contraintes de la question : ville, département, rayon autour d'une ville, période.
- **Les lignes sont mélangées.** Tu ne sais pas quel système a trouvé quel événement, ni à quel rang. C'est voulu : ton jugement ne doit pas être influencé par l'ordre.
- **N'utilise que les informations de la ligne** : titre, dates, lieu, extrait, mots-clés, conditions, âge. C'est exactement ce que voit le juge automatique (RAGAS), et la comparaison n'a de sens qu'à information égale. Le lien ne sert qu'en dernier recours, si la ligne est vraiment trop pauvre pour juger. Indique-le alors en commentaire (« vérifié sur le lien »).

## Échelle

| Note | Signification | Question à se poser |
|---|---|---|
| **2** | **Pertinent** | « Je le proposerais tel quel à l'utilisateur. » Bon thème, et toutes les contraintes (lieu, période) sont respectées. |
| **1** | **Partiellement pertinent** | Bon thème mais une contrainte est ratée (mauvaise ville, mauvaise date), **ou** thème voisin (ex. une visite de domaine viticole sans dégustation annoncée). |
| **0** | **Hors sujet** | Autre thème, même si le lieu et la date sont bons. |

## Règles pour les cas difficiles

1. **Le titre ne suffit pas.** Une pièce de théâtre intitulée « Dégustation de vin » est un **spectacle**. Elle vaut **0** pour « une dégustation de vins ».
2. **Les dates comptent au chevauchement.** Une exposition ouverte du 2 février au 17 avril est valable « ce week-end » (14-15 mars).
3. **Un thème trop large ne vaut pas un thème précis.** Pour « un concert de jazz », un concert sans précision de style vaut **1** (voisin), pas 2.
4. **Les requêtes sans réponse** (Q14 Taylor Swift à Rodez, Q15 ski nautique en Lozère) : la plupart des lignes vaudront **0**, et c'est normal. On mesure justement si le système le « sait ». Un hommage à Taylor Swift dans une autre ville vaut **1**.
5. **Pour les contraintes géographiques** :
   - **une ville demandée** : une autre ville vaut au mieux **1**, même voisine ;
   - **un rayon (« près de Montpellier », 20 km)** : vérifie la commune ; en cas de doute, mets 1 et un commentaire ;
   - **une liste de départements** : l'événement doit être dans l'un d'eux.
6. **Q05 « Que faire à Toulouse ce week-end ? »** : le thème est libre. Tout événement grand public **à Toulouse** qui a lieu le 14 ou le 15 mars vaut **2**. Une formation professionnelle ou un événement réservé à un public restreint vaut **1**.
7. **En cas de doute entre deux notes**, choisis la plus basse et écris pourquoi en commentaire.

## Conseils pratiques

- Annote **une requête à la fois** (les lignes sont triées par `query_id`). Relis d'abord la question et la colonne `attendu`.
- **Ne modifie aucune autre colonne**, en particulier `query_id` et `uid`, qui servent à relier tes notes aux résultats.
- Garde le format **CSV** à l'enregistrement : « Enregistrer sous » → CSV UTF-8 (séparateur point-virgule).
- Compte **1 à 2 heures**. Tu peux t'arrêter en route : les lignes sans note sont simplement ignorées.

## Cas relevés après l'annotation

L'analyse des résultats (désaccords avec RAGAS, notebook `evaluation.ipynb`, section 5) a fait apparaître des cas que les règles ci-dessus ne tranchaient pas. Ils sont documentés ici pour une prochaine annotation. **Les 144 notes existantes n'ont pas été modifiées** : les métriques reflètent le jugement tel qu'il a été fait.

| Cas | Règle proposée | Effet sur l'annotation actuelle |
|---|---|---|
| **Événement déjà terminé** au 13 mars 2026, pour une question **sans période** (Q01, Q02, Q12…) | Au plus **1** : on ne peut pas le proposer à l'utilisateur. | 8 paires notées 2 sont des événements passés. RAGAS, qui reçoit la date du jour, les juge plus sévèrement. |
| **Titre générique** (« Spectacle », « Exposition », « Concert ») | Juger sur la description et les mots-clés ; si elle ne permet pas de conclure, **1**. | Plusieurs désaccords forts avec RAGAS portent sur ces fiches. |
| **Condition pratique** (accessibilité, gratuité, âge) | **2** seulement si la condition est **écrite** dans la fiche ; sinon **1** au mieux. | Concerne Q08 et Q11. |
| **Zone géographique** (« les Pyrénées ») | La liste de départements de la colonne `attendu` fait foi ; hors liste, **1** au mieux (règle 5). | Concerne Q10. |
| **Période relative ambiguë** | Q06 « pour la fin d'année » : vu du 13 mars 2026, la fin d'année est **décembre 2026**, alors que le jeu de test attend **décembre 2025**. | Ambiguïté de la requête, pas de l'annotation : à reformuler (« fin d'année 2025 ») dans une prochaine version. |
