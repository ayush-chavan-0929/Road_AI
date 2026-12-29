# RoadGuard AI --- Complete Detailed Project Plan

# Comprehensive AI Project Development Plan

## Three Independent Projects: Road Hazard Intelligence, Digital Scam Awareness, and Food Surplus Redistribution

**Document type:** Technical project plan\
**Target level:** Intermediate\
**Suggested duration:** 10--12 weeks per project\
**Suggested team size:** 1--3 members\
**Primary implementation language:** Python\
**Backend preference:** FastAPI\
**Frontend preference:** React (or Streamlit for a faster academic
prototype)\
**Document status:** Initial implementation blueprint

------------------------------------------------------------------------

# 1. Executive Overview

This document defines three separate, independently implementable AI
projects. Each project addresses a practical problem and includes a
proposed architecture, technology stack, step-by-step workflow, data
requirements, model development plan, APIs, database design, evaluation
methodology, testing strategy, risks, and implementation milestones.

The projects are:

1.  **RoadGuard AI** --- An intelligent computer-vision and geospatial
    framework for road-hazard detection and risk prioritisation.
2.  **ScamShield AI** --- An explainable framework for detecting
    potentially fraudulent digital messages and URLs and educating users
    about warning signs.
3.  **FoodBridge AI** --- A food-surplus prediction and redistribution
    optimisation platform connecting food donors with eligible
    collection partners.

These are proposed project names and technical directions. They are not
claims that the concepts are globally unprecedented. A literature review
and comparison with existing systems should be completed before making
novelty claims.

## 1.1 Common engineering principles

-   Build each project as a separate application with its own database
    and deployment configuration.
-   Start with a simple, measurable baseline before adding advanced AI
    components.
-   Prefer pretrained models and conventional ML before attempting
    expensive model training.
-   Keep model inference separate from business logic.
-   Record model version, input metadata, prediction, confidence and
    evaluation results.
-   Make user-facing explanations evidence-based. Do not present model
    confidence as certainty.
-   Use synthetic data only for development and clearly label it. Do not
    report synthetic results as real-world impact.
-   Obtain consent and minimise personal data collection.
-   Use human review for consequential decisions.

## 1.2 Recommended shared technology foundation

  -----------------------------------------------------------------------
  Layer                   Recommended technology  Purpose
  ----------------------- ----------------------- -----------------------
  Programming             Python 3.11+            AI, backend and data
                                                  processing

  Backend                 FastAPI, Pydantic       REST APIs and
                                                  validation

  Frontend                React + TypeScript      Production-style web
                                                  interface

  Rapid prototype UI      Streamlit               Optional alternative
                                                  for early demos

  Database                PostgreSQL              Structured application
                                                  data

  Geospatial database     PostGIS                 Location queries and
                                                  spatial analysis

  ORM / migrations        SQLAlchemy, Alembic     Database access and
                                                  schema evolution

  Data processing         Pandas, NumPy           Data preparation and
                                                  analysis

  ML utilities            scikit-learn            Baselines,
                                                  preprocessing and
                                                  metrics

  Model tracking          MLflow (optional)       Model versions and
                                                  experiment tracking

  Testing                 pytest, HTTPX,          Unit, API and UI
                          Playwright (optional)   testing

  Packaging               Docker, Docker Compose  Reproducible local
                                                  deployment

  API documentation       FastAPI OpenAPI /       Interactive API
                          Swagger UI              documentation

  Version control         Git                     Source control

  Mapping                 Leaflet / React-Leaflet Interactive maps

  Visualisation           Plotly / Recharts       Charts and dashboards
  -----------------------------------------------------------------------

**Deployment note:** A local Docker Compose deployment is sufficient for
an academic prototype. A cloud deployment can be added after the
end-to-end workflow is stable.

------------------------------------------------------------------------

# PART A --- ROADGUARD AI

# 2. Project 1: AI-Based Road Hazard and Accident Risk Mapping

## 2.1 Project summary

**Proposed title:** RoadGuard AI: An Intelligent Computer Vision and
Geospatial Framework for Road Hazard Detection and Risk Prioritisation.

### Problem statement

Road users encounter potholes, damaged road surfaces, open manholes,
debris and waterlogging. Reports may be scattered across different
channels, duplicated, incomplete or lacking accurate location
information. This makes it difficult for a maintenance team to
understand where hazards are recurring and which reported locations
should be inspected first.

### Proposed solution

Build a web application where a user can submit a road photograph and
its location. The system detects supported road hazards, assigns a
severity estimate, identifies potentially duplicate reports and displays
reported hazards on a map. A prioritisation engine ranks reports for
human inspection.

The system is a **hazard reporting and prioritisation aid**, not an
accident prediction authority. It should not claim that a detected
pothole will cause an accident or that its risk score is a calibrated
accident probability unless validated against suitable accident data.

## 2.2 Objectives

1.  Detect selected road hazards from uploaded images.
2.  Classify each detected hazard into supported categories.
3.  Estimate visual severity using defined and documented criteria.
4.  Associate reports with coordinates, timestamps and optional
    descriptions.
5.  identify duplicate or near-duplicate reports.
6.  Aggregate reports into geographic hotspots.
7.  Generate an explainable maintenance-priority score.
8.  Provide a dashboard for reviewing and managing reports.
9.  Evaluate the model and prioritisation approach using labelled test
    data.

## 2.3 Initial scope

### Include in the first version

-   Pothole detection.
-   Road-surface damage detection, if the chosen dataset supports it.
-   Image upload and preview.
-   Manual location selection or GPS coordinates.
-   Detection bounding boxes and confidence scores.
-   Severity categories such as low, medium and high.
-   Duplicate-report suggestions.
-   Map-based report visualisation.
-   Priority queue for inspection.
-   Admin review and status updates.

### Defer until a later version

-   Live dashcam video processing.
-   Automatic accident prediction.
-   Real-time integration with municipal systems.
-   Automatic dispatch of repair teams.
-   Detection of every possible road hazard.
-   Claims of measured accident reduction.

Limit the first model to categories for which adequate labelled data is
available. Do not promise open-manhole or waterlogging detection unless
the selected dataset supports those classes or a separate labelled
dataset is created.

## 2.4 Recommended technology stack

  -----------------------------------------------------------------------
  Component               Recommended technology  Notes
  ----------------------- ----------------------- -----------------------
  Image detection         Ultralytics YOLO or     Select model version
                          another documented      after licence and
                          object detector         performance review

  Image processing        OpenCV, Pillow          Resizing, validation
                                                  and visualisation

  Model training          PyTorch                 Fine-tuning where
                                                  necessary

  Data analysis           Pandas, NumPy           Dataset inspection

  Geospatial processing   GeoPandas, Shapely      Spatial aggregation

  Spatial database        PostgreSQL + PostGIS    Store coordinates and
                                                  query nearby reports

  Duplicate image search  Image embeddings using  Candidate retrieval,
                          a pretrained vision     not final proof of
                          encoder                 duplication

  Backend                 FastAPI                 Upload, inference and
                                                  report APIs

  Frontend                React + TypeScript      User and admin
                                                  interface

  Map                     Leaflet / React-Leaflet Map pins, clusters and
                                                  filters

  Charts                  Recharts / Plotly       Hazard trends and
                                                  categories

  Testing                 pytest, HTTPX           Unit and API tests
  -----------------------------------------------------------------------

### Model-selection guidance

Start with a pretrained object detector and a small, relevant
road-damage dataset. Establish a baseline before fine-tuning. Compare at
least two model configurations only if time and compute permit.

Potential dataset starting point: - Road Damage Dataset (RDD):
https://github.com/sekilab/RoadDamageDetector

Review dataset version, annotation format, class definitions, licence
and geographic representation before use. A model trained on one country
or road type may not generalise to local road conditions.

## 2.5 High-level architecture

``` text
Citizen / Reporter
       |
       v
React Web Application
       |
       v
FastAPI Backend
       |
       +----------------------+
       |                      |
       v                      v
Image Validation        Location Validation
       |                      |
       v                      |
Road Hazard Detection          |
       |                      |
       v                      |
Hazard Classification         |
       |                      |
       v                      |
Severity Estimation           |
       |                      |
       +----------+-----------+
                  |
                  v
        Duplicate Candidate Search
                  |
                  v
          Risk / Priority Engine
                  |
                  v
       PostgreSQL + PostGIS
                  |
          +-------+--------+
          |                |
          v                v
   Public Map View    Admin Dashboard
```

## 2.6 Step-by-step processing flow

### Step 1: User submits a report

The user: - Uploads a road image. - Provides GPS coordinates or selects
a point on a map. - Optionally enters a short description. - Confirms
the approximate date and time. - Submits the report.

Input validation: - Accept only supported image formats. - Enforce
file-size and image-dimension limits. - Reject corrupted files. - Strip
unnecessary EXIF metadata before storage or sharing. - Validate
coordinate ranges. - Ask for location permission only when required.

### Step 2: Image preprocessing

The backend: 1. Reads the image safely. 2. Checks image dimensions and
format. 3. Corrects orientation if needed. 4. Resizes or letterboxes
according to the model's input requirements. 5. Applies normalisation
expected by the selected model. 6. Stores the original and processed
image using controlled storage.

### Step 3: Road-hazard detection

The detection model returns: - Class label. - Bounding box. - Confidence
score. - Model version.

Example output:

``` json
{
  "detections": [
    {
      "class": "pothole",
      "confidence": 0.91,
      "bbox": [120, 80, 340, 260]
    }
  ]
}
```

The values above are illustrative, not actual model results.

### Step 4: Hazard classification and severity estimation

For each detected hazard: - Determine the supported hazard category. -
Calculate visual attributes where possible, such as relative
bounding-box area. - Apply a documented severity rubric. - Return low,
medium or high severity with the factors used.

A first prototype can use a rule-based severity score. For example:

``` text
Severity score =
    weighted visual size
  + weighted model confidence
  + weighted user-reported impact
```

Do not treat model confidence as a measure of physical danger.
Confidence indicates model certainty about its prediction, not hazard
severity. Keep the two values separate.

A better initial severity rubric can consider: - Apparent size relative
to visible road area. - Position within the road image, if reliably
identified. - Number of hazards in the report. - Human reviewer
confirmation. - User-reported obstruction or vehicle impact.

### Step 5: Duplicate-report detection

Retrieve candidate reports using: - Geographic distance. - Time
window. - Hazard category. - Image embedding similarity. - Optional
textual similarity.

A candidate should be marked as a **possible duplicate**, not
automatically deleted or merged. An admin or reviewer can confirm the
match.

### Step 6: Geospatial hotspot analysis

Use PostGIS to: - Find reports within a specified radius. - Aggregate
reports by road segment or grid cell. - Count repeat reports. - Show
trends by date range. - Filter by hazard type and severity.

For the prototype, use a simple grid or distance-based clustering.
Consider DBSCAN for spatial clusters if the dataset size and coordinate
quality support it.

### Step 7: Maintenance-priority ranking

Create an explainable priority score from documented factors, such as: -
Confirmed severity. - Number of independent reports. - Recency of
reports. - Proximity to sensitive locations, if reliable data is
available. - Reviewer-confirmed status.

Example:

``` text
Priority score =
    0.40 × severity component
  + 0.25 × repeat-report component
  + 0.20 × recency component
  + 0.15 × location-context component
```

These weights are placeholders. Tune them using expert feedback or a
labelled validation set. If no validated ground truth exists, describe
the output as a prioritisation score, not an objective risk probability.

### Step 8: Dashboard and review

The user-facing dashboard shows: - Submitted reports. - Detection
results. - Map location. - Report status.

The admin dashboard shows: - Hazard clusters. - Possible duplicate
reports. - Severity distribution. - High-priority reports. - Review and
resolution status.

## 2.7 Suggested database design

### `users`

-   `user_id` --- primary key
-   `name` --- optional display name
-   `email` --- optional, unique where collected
-   `role` --- reporter, reviewer, admin
-   `created_at`

### `road_reports`

-   `report_id` --- primary key
-   `user_id` --- nullable foreign key
-   `latitude`
-   `longitude`
-   `description`
-   `image_path`
-   `reported_at`
-   `status` --- submitted, processing, under_review, accepted,
    rejected, resolved
-   `created_at`

### `hazard_detections`

-   `detection_id` --- primary key
-   `report_id` --- foreign key
-   `hazard_type`
-   `confidence`
-   `bbox`
-   `severity`
-   `severity_factors` --- JSON
-   `model_version`
-   `created_at`

### `duplicate_candidates`

-   `candidate_id` --- primary key
-   `report_id`
-   `possible_duplicate_report_id`
-   `geo_distance`
-   `image_similarity`
-   `text_similarity`
-   `review_status`

### `road_hotspots`

-   `hotspot_id`
-   `geometry`
-   `hazard_count`
-   `dominant_hazard_type`
-   `priority_score`
-   `last_updated`

### `review_actions`

-   `action_id`
-   `report_id`
-   `reviewer_id`
-   `action`
-   `remarks`
-   `created_at`

Use PostGIS geometry types and spatial indexes for geographic queries.

## 2.8 Suggested API endpoints

  Method   Endpoint                                   Purpose
  -------- ------------------------------------------ ------------------------------
  POST     `/api/v1/reports`                          Submit a road report
  GET      `/api/v1/reports/{report_id}`              Retrieve report details
  GET      `/api/v1/reports`                          List and filter reports
  POST     `/api/v1/reports/{report_id}/analyse`      Trigger detection
  GET      `/api/v1/reports/{report_id}/detections`   Retrieve detections
  GET      `/api/v1/hotspots`                         Retrieve geographic hotspots
  GET      `/api/v1/map/reports`                      Retrieve map data
  POST     `/api/v1/reports/{report_id}/review`       Review a report
  PATCH    `/api/v1/reports/{report_id}/status`       Update report status

## 2.9 Evaluation methodology

### Detection evaluation

-   Precision.
-   Recall.
-   F1-score.
-   Mean Average Precision (mAP).
-   Per-class performance.

### Severity evaluation

-   Agreement with human-labelled severity.
-   Confusion matrix.
-   Weighted F1-score.
-   Inter-reviewer agreement where multiple reviewers label examples.

### Duplicate detection evaluation

-   Precision@K.
-   Recall@K.
-   False duplicate rate.
-   Reviewer confirmation rate.

### Geospatial evaluation

-   Hotspot precision against manually labelled or independently
    verified areas.
-   Spatial cluster stability.
-   Percentage of reports successfully geocoded.

### Baselines

Compare: 1. Manual keyword/category reporting. 2. Detection-only model.
3. Detection plus severity and duplicate-aware prioritisation.

## 2.10 Risks and mitigations

  ---------------------------------------------------------------------
  Risk                               Mitigation
  ---------------------------------- ----------------------------------
  Local road images differ from      Collect a small local validation
  training data                      set and report domain limitations

  Poor lighting or weather           Test under different conditions;
                                     flag low-quality images

  False detections                   Display confidence and allow human
                                     review

  Inaccurate GPS                     Allow manual map correction

  Duplicate reports are not exact    Use candidate suggestions and
  matches                            reviewer confirmation

  Severity score is subjective       Publish a rubric and obtain
                                     reviewer labels

  Privacy in uploaded images         Blur faces/number plates where
                                     practical; minimise retention
  ---------------------------------------------------------------------

## 2.11 Deliverables

-   Road hazard detection model.
-   Image upload and reporting application.
-   Geospatial report database.
-   Duplicate candidate detection module.
-   Explainable priority-ranking engine.
-   Public map and admin dashboard.
-   Evaluation report and test dataset documentation.

------------------------------------------------------------------------

------------------------------------------------------------------------

# 5. Cross-Project Development Standards

Although these are three separate applications, use a consistent
engineering process.

## 5.1 Suggested repository structure

Create a separate repository for each project.

``` text
project-name/
|
|-- backend/
|   |-- app/
|   |   |-- api/
|   |   |-- core/
|   |   |-- models/
|   |   |-- schemas/
|   |   |-- services/
|   |   |-- repositories/
|   |   |-- ml/
|   |   |-- utils/
|   |   |-- main.py
|   |-- tests/
|   |-- requirements.txt
|   |-- Dockerfile
|
|-- frontend/
|   |-- src/
|   |   |-- components/
|   |   |-- pages/
|   |   |-- services/
|   |   |-- hooks/
|   |   |-- types/
|   |-- package.json
|
|-- data/
|   |-- raw/
|   |-- processed/
|   |-- external/
|   |-- README.md
|
|-- notebooks/
|-- models/
|-- docs/
|-- scripts/
|-- docker-compose.yml
|-- .env.example
|-- README.md
```

Do not commit secrets, private datasets, personal information or large
model files to Git.

## 5.2 Recommended implementation sequence

For each project, follow this sequence:

1.  Define the exact problem and target user.
2.  Write functional and non-functional requirements.
3.  Review existing systems and research papers.
4.  Identify a dataset and verify its licence.
5.  Define labels and evaluation metrics.
6.  Build a baseline model.
7.  Evaluate the baseline and document limitations.
8.  Develop the proposed improvement.
9.  Build the backend and database.
10. Integrate the AI model.
11. Build the frontend.
12. Perform end-to-end testing.
13. Compare results against baselines.
14. Prepare the report and demonstration.

## 5.3 Engineering quality gates

  Gate           Exit criteria
  -------------- -------------------------------------------------------
  Requirements   Scope and acceptance criteria documented
  Data           Source, licence, labels and splits documented
  Baseline       Reproducible baseline metrics available
  Model          Evaluation on held-out data completed
  Backend        API validation and error handling tested
  Database       Migrations and constraints tested
  UI             Main user workflow works end to end
  Security       Input validation, access control and privacy reviewed
  Evaluation     Baseline comparison and limitations documented
  Final demo     Reproducible demo with known test cases

------------------------------------------------------------------------

# 6. Suggested 10--12 Week Schedule Per Project

This schedule is for one project at a time. It is not a recommendation
to build all three fully within 10--12 weeks.

  -----------------------------------------------------------------------
  Week                    Activities              Expected output
  ----------------------- ----------------------- -----------------------
  1                       Problem definition,     Problem statement and
                          literature review,      scope
                          requirements            

  2                       Dataset discovery,      Dataset card and data
                          collection and audit    pipeline

  3                       Cleaning, labelling and Prepared dataset
                          exploratory analysis    

  4                       Baseline model and      Baseline metrics
                          first evaluation        

  5                       Proposed model /        Improved model
                          intelligence logic      

  6                       Error analysis, tuning  Model evaluation report
                          and explainability      

  7                       Database and backend    Working backend
                          APIs                    

  8                       Frontend and user       Functional UI
                          workflows               

  9                       Integration and         Integrated prototype
                          end-to-end testing      

  10                      Performance, security   Test report
                          and usability testing   

  11                      Final evaluation and    Results chapter
                          baseline comparison     

  12                      Documentation,          Final submission
                          presentation and demo   
                          rehearsal               
  -----------------------------------------------------------------------

For a shorter 8--10 week schedule, combine weeks 1--2, 4--5 and 10--11.
Do not skip dataset auditing or final evaluation.

------------------------------------------------------------------------

# 7. Academic Research and Documentation Plan

Each project should have its own report.

## 7.1 Recommended report chapters

1.  Abstract.
2.  Introduction.
3.  Problem statement.
4.  Motivation and real-world relevance.
5.  Literature review.
6.  Existing system and limitations.
7.  Research gap.
8.  Proposed methodology.
9.  System architecture.
10. Dataset description and preparation.
11. Model development.
12. Implementation.
13. Experimental setup.
14. Results and discussion.
15. Limitations and ethical considerations.
16. Future scope.
17. Conclusion.
18. References.

## 7.2 How to establish research novelty

Do not write that a project is novel simply because it combines multiple
technologies.

Instead:

1.  Identify 8--15 relevant research papers and existing solutions.
2.  Record their problem, method, dataset and limitations.
3.  Identify a narrow limitation that can be tested.
4.  Formulate a research question.
5.  Define a measurable proposed improvement.
6.  Compare against an appropriate baseline.
7.  Report negative as well as positive results.

Potential research questions:

  ---------------------------------------------------------------------
  Project                            Example research question
  ---------------------------------- ----------------------------------
  RoadGuard AI                       Does combining visual severity,
                                     repeat reports and geospatial
                                     context improve
                                     hazard-prioritisation quality over
                                     detection confidence alone?

  ScamShield AI                      Does combining message semantics
                                     and URL features improve
                                     phishing/scam detection while
                                     controlling false positives?

  FoodBridge AI                      Does capacity- and deadline-aware
                                     allocation improve the quantity of
                                     eligible surplus collected
                                     compared with nearest-recipient
                                     matching?
  ---------------------------------------------------------------------

These are research hypotheses to investigate, not assumed findings.

------------------------------------------------------------------------

# 8. Final Project Comparison and Selection Guidance

  -----------------------------------------------------------------------
  Criterion         RoadGuard AI      ScamShield AI     FoodBridge AI
  ----------------- ----------------- ----------------- -----------------
  Main AI area      Computer Vision   NLP + ML          Forecasting +
                                                        Optimisation

  Data availability Moderate          Relatively good   Variable

  Hardware          GPU helpful       CPU-friendly      CPU-friendly
                                      baseline          

  External          Maps and location Threat data       Donor and NGO
  dependencies                        sources           participation

  Main challenge    Local image       False positives   Reliable surplus
                    generalisation    and evolving      and collection
                                      scams             data

  Demo simplicity   High              Very high         High

  Social impact     Road safety       Digital safety    Food waste
                                                        reduction

  Research          Detection and     Classification    Forecasting and
  evaluation        ranking           and calibration   optimisation
  -----------------------------------------------------------------------

## Practical recommendation

-   Choose **RoadGuard AI** if you want a visually impressive
    computer-vision project with a map-based demonstration.
-   Choose **ScamShield AI** if you want a relatively self-contained
    project with accessible datasets and a clear user workflow.
-   Choose **FoodBridge AI** if you want a project combining machine
    learning, optimisation and a practical social-impact workflow.

For a first complete implementation, ScamShield AI is likely to have the
lowest external-data dependency. RoadGuard AI offers a strong visual
demonstration. FoodBridge AI has the greatest dependency on reliable
operational data and real-world partners.

------------------------------------------------------------------------

# 9. Minimum Viable Product Definition

To avoid scope creep, the first working version of each project should
be limited as follows.

## RoadGuard AI MVP

-   Upload one road image.
-   Detect supported road-damage classes.
-   Display bounding boxes and confidence.
-   Enter or select location.
-   Store the report.
-   Display reports on a map.
-   Show a basic, explainable priority score.

## ScamShield AI MVP

-   Paste a message or URL.
-   Classify the message.
-   Analyse URL features.
-   Combine signals into a risk category.
-   Display warning signs and safe next steps.
-   Save anonymised feedback.

## FoodBridge AI MVP

-   Upload historical demand data.
-   Forecast demand for a selected period.
-   Enter confirmed available surplus.
-   Register a small set of recipients.
-   Filter recipients using category, distance and capacity.
-   Generate a ranked match or allocation.
-   Record collection status.

Only after each MVP works end to end should advanced models, extra input
types or external integrations be added.

------------------------------------------------------------------------

# 10. Final Checklist Before Development

## Common

-   [ ] Finalise one project scope.
-   [ ] Identify target users.
-   [ ] Complete literature review.
-   [ ] Confirm dataset licence and suitability.
-   [ ] Define baseline and evaluation metrics.
-   [ ] Create architecture and database diagrams.
-   [ ] Set up Git repository and development environment.

## RoadGuard AI

-   [ ] Confirm road-hazard classes.
-   [ ] Select and audit the dataset.
-   [ ] Establish detector baseline.
-   [ ] Define severity rubric.
-   [ ] Implement geospatial storage.
-   [ ] Implement duplicate candidate search.
-   [ ] Validate prioritisation with reviewers.

## ScamShield AI

-   [ ] Define scam taxonomy.
-   [ ] Audit message and URL datasets.
-   [ ] Build rule-based and ML baselines.
-   [ ] Implement OCR if screenshot input is in scope.
-   [ ] Build URL feature extraction safely.
-   [ ] Implement evidence-grounded explanations.
-   [ ] Test false positives and false negatives.

## FoodBridge AI

-   [ ] Define donor and recipient workflows.
-   [ ] Identify demand data.
-   [ ] Define units and food categories.
-   [ ] Build forecasting baseline.
-   [ ] Define food eligibility rules with appropriate guidance.
-   [ ] Implement recipient matching.
-   [ ] Validate allocations and collection tracking.

**Final principle:** A successful academic AI project is not measured by
the number of technologies used. It is measured by how clearly it
defines a real problem, how rigorously it evaluates its proposed
solution, and how honestly it communicates its results and limitations.
