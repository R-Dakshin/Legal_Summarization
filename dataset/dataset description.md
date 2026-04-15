# Dataset Description
 ## 1.1 About the dataset

The dataset is prepared from 1378 unique documents of cases judged by Madras High Court for making legal predictions using Data Analytics and Machine Learning.

<b><ins>Source of Legal Documents:</ins></b>  Manupatra Legal Database

<b><ins>Types of files:</ins></b>  JSON, TXT and CSV.

<b><ins>Number of entries:</ins></b>  1378.

<b><ins>Number of features:</ins></b>  36.

<table>
 <tr>
  <th>File Type</th>
  <th>Purpose</th>
  <th>File Names</th>
 </tr>
 <tr>
  <td>JSON</td>
  <td>Legal Entities particularly Sections, Acts and Articles generated using Named Entity Recognition(NER) and Case Metadata obtained using String Matching Techniques and Regular Expressions.</td>
  <td>
  <ol>
  <li>legal_entities.json : Legal Entities</li>
  <li>case_metadata.json : Case Metadata</li>
  </ol>
  <td>
 </tr>
 <tr>
  <td>TXT</td>
  <td>All text data from the legal documents including facts, judgments and casenotes at different stages of preprocessing N1, N2, N3 and N4.</td>
  <td>All text files as mapped in the columns of the CSV dataset</td>
 </tr>
 <tr>
  <td>CSV</td>
  <td>All single valued columns comprising of numerical data, file paths and other case data</td>
  <td>clean_data.csv : Overall CSV dataset</td>
 </tr>
</table>

 ## 1.2 About the Structure of the dataset in CSV

<table>
  <tr>
    <th>Column</th>
    <th>Non-Null Columns</th>
    <th>Data Type</th>
  </tr>
  <tr>
    <td>ID</td>
    <td>1378</td>
    <td>String</td>
  </tr>
  <tr>
    <td>Batch ID</td>
    <td>1378</td>
    <td>String</td>
  </tr>
  <tr>
    <td>File Name</td>
    <td>1378</td>
    <td>String</td>
  </tr>
  <tr>
    <td>Day of Case</td>
    <td>1378</td>
    <td>String</td>
  </tr>
  <tr>
    <td>Month of Case</td>
    <td>1378</td>
    <td>String</td>
  </tr>
  <tr>
    <td>Year of Case</td>
    <td>1378</td>
    <td>String</td>
  </tr>
  <tr>
    <td>High Court</td>
    <td>1378</td>
    <td>String</td>
  </tr>
  <tr>
    <td>Bench</td>
    <td>1378</td>
    <td>String</td>
  </tr>
  <tr>
    <td>Coram Strength</td>
    <td>1378</td>
    <td>Integer</td>
  </tr>
  <tr>
    <td>Number of Equivalent Citations</td>
    <td>1378</td>
    <td>Integer</td>
  </tr>
  <tr>
    <td>Count of Sections</td>
    <td>1378</td>
    <td>Integer</td>
  </tr>
  <tr>
    <td>Count of Acts</td>
    <td>1378</td>
    <td>String</td>
  </tr>
  <tr>
    <td>Count of Articles</td>
    <td>1378</td>
    <td>String</td>
  </tr>
  <tr>
    <td>Case_Note_N1</td>
    <td>1378</td>
    <td>String</td>
  </tr>
  <tr>
    <td>Case_Note_N2</td>
    <td>1378</td>
    <td>String</td>
  </tr>
  <tr>
    <td>Case_Note_N3</td>
    <td>1378</td>
    <td>String</td>
  </tr>
  <tr>
    <td>Case_Note_N4</td>
    <td>1378</td>
    <td>String</td>
  </tr>
  <tr>
    <td>Facts_N1</td>
    <td>1378</td>
    <td>String</td>
  </tr>
  <tr>
    <td>Facts_N2</td>
    <td>1378</td>
    <td>String</td>
  </tr>
  <tr>
    <td>Facts_N3</td>
    <td>1378</td>
    <td>String</td>
  </tr>
  <tr>
    <td>Facts_N4</td>
    <td>1378</td>
    <td>String</td>
  </tr>
  <tr>
    <td>Judgment_N1</td>
    <td>1378</td>
    <td>String</td>
  </tr>
  <tr>
    <td>Judgment_N2</td>
    <td>1378</td>
    <td>String</td>
  </tr>
  <tr>
    <td>Judgment_N3</td>
    <td>1378</td>
    <td>String</td>
  </tr>
  <tr>
    <td>Judgment_N4</td>
    <td>1378</td>
    <td>String</td>
  </tr>
  <tr>
    <td>Judgement</td>
    <td>1378</td>
    <td>String</td>
  </tr>
</table>

## 1.3 Structure of JSON documents

### 1.3.1 Legal Entities JSON

```json
 id:{
  "Sections": List,
  "Acts": List,
  "Articles": List
 }
```

### 1.3.2 Case Metadata JSON

```json
 id:{
  "Equivalent Citation": List,
  "Appellants": List,
  "Respondent": List,
  "Counsels for Appellant": String,
  "Counsels for Respondent": String,
  "Coram": List,
  "Petitions":{
    "Petitions": List,
    "Yearwise Frequency":{
      "<Year in yyyy format>" : Integer,
      ...,
      "<Year in yyyy format>" : Integer
    }
  }
 }
```
## 1.4 Models Used for Information Extraction
<ol>
<li>Named Entity Recognition from SpaCy</li>
<li>Gensim Doc2Vec and Logistic Regression from sklearn</li>
</ol>
