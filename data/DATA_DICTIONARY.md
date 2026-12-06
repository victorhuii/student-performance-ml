# Data dictionary

This dictionary describes the Portuguese student table used for modeling, `data/raw/student-por.csv`. The mathematics file has the same columns and is kept only for reference. Definitions come from the UCI file `data/raw/student.txt` and the UCI dataset page for Student Performance (DOI `10.24432/C5TG7T`).

The target is `G3`, the final grade. Experiment A uses every other column except `G1` and `G2`. Experiment B uses every other column, including `G1` and `G2`.

Experiment A is not a beginning-of-semester prediction. It excludes the two earlier grades, but several remaining fields describe behavior or support during the course, and the documentation does not say when the questionnaire was administered.

Ordered survey items are stored as integers and are left as integers in the model matrix. That choice treats the space between adjacent codes as equal. Nominal and yes/no fields are one-hot encoded inside the shared preprocessor.

Personal fields in this table include sex, family structure, alcohol use, health, and romantic relationship. They remain available as predictors for the predictive question. The later project write-up still needs to discuss privacy, bias, and whether the team wants to exclude any of them. This dictionary does not make that decision.

## Identifier and timing

`row_index` in `results/splits/` is the row position in the cleaned Portuguese file, starting at 0. It is not a student ID. The same student can appear in the mathematics file, but the two course files are not merged.

| Timing label | Meaning |
| --- | --- |
| Background or past | The attribute definition refers to a demographic fact or to something that happened before this course. |
| Course or survey; timing not stated | The name refers to behavior, support, or a survey answer, and `student.txt` does not give the collection date. |
| After period 1 or 2 | The grade exists only after that grading period. |
| Target | Final outcome. Not a predictor. |

## Columns

| Column | Description | Coding | Experiment A | Experiment B | Timing |
| --- | --- | --- | --- | --- | --- |
| school | Student's school | `GP` Gabriel Pereira, `MS` Mousinho da Silveira | Yes | Yes | Background or past |
| sex | Student's sex | `F` female, `M` male | Yes | Yes | Background or past |
| age | Student's age | Integer, 15 to 22 | Yes | Yes | Background or past |
| address | Home address type | `U` urban, `R` rural | Yes | Yes | Background or past |
| famsize | Family size | `LE3` at most 3, `GT3` greater than 3 | Yes | Yes | Background or past |
| Pstatus | Parent's cohabitation status | `T` living together, `A` apart | Yes | Yes | Background or past |
| Medu | Mother's education | 0 none, 1 primary (4th grade), 2 5th–9th grade, 3 secondary, 4 higher education | Yes | Yes | Background or past |
| Fedu | Father's education | Same codes as `Medu` | Yes | Yes | Background or past |
| Mjob | Mother's job | `teacher`, `health`, `services`, `at_home`, `other` | Yes | Yes | Background or past |
| Fjob | Father's job | Same codes as `Mjob` | Yes | Yes | Background or past |
| reason | Reason for choosing this school | `home`, `reputation`, `course`, `other` | Yes | Yes | Background or past |
| guardian | Student's guardian | `mother`, `father`, `other` | Yes | Yes | Background or past |
| traveltime | Home-to-school travel time | 1 under 15 min, 2 15–30 min, 3 30 min–1 hour, 4 over 1 hour | Yes | Yes | Background or past |
| studytime | Weekly study time | 1 under 2 hours, 2 2–5 hours, 3 5–10 hours, 4 over 10 hours | Yes | Yes | Course or survey; timing not stated |
| failures | Number of past class failures | Integer count. The codebook says `n` if `1 <= n < 3`, otherwise 4. The file also contains 0. | Yes | Yes | Background or past |
| schoolsup | Extra educational support | `yes`, `no` | Yes | Yes | Course or survey; timing not stated |
| famsup | Family educational support | `yes`, `no` | Yes | Yes | Course or survey; timing not stated |
| paid | Extra paid classes in this course subject | `yes`, `no` | Yes | Yes | Course or survey; timing not stated |
| activities | Extra-curricular activities | `yes`, `no` | Yes | Yes | Course or survey; timing not stated |
| nursery | Attended nursery school | `yes`, `no` | Yes | Yes | Background or past |
| higher | Wants to take higher education | `yes`, `no` | Yes | Yes | Course or survey; timing not stated |
| internet | Internet access at home | `yes`, `no` | Yes | Yes | Course or survey; timing not stated |
| romantic | In a romantic relationship | `yes`, `no` | Yes | Yes | Course or survey; timing not stated |
| famrel | Quality of family relationships | 1 very bad to 5 excellent | Yes | Yes | Course or survey; timing not stated |
| freetime | Free time after school | 1 very low to 5 very high | Yes | Yes | Course or survey; timing not stated |
| goout | Going out with friends | 1 very low to 5 very high | Yes | Yes | Course or survey; timing not stated |
| Dalc | Workday alcohol consumption | 1 very low to 5 very high | Yes | Yes | Course or survey; timing not stated |
| Walc | Weekend alcohol consumption | 1 very low to 5 very high | Yes | Yes | Course or survey; timing not stated |
| health | Current health status | 1 very bad to 5 very good | Yes | Yes | Course or survey; timing not stated |
| absences | Number of school absences | Integer, documented range 0 to 93 | Yes | Yes | Course or survey; timing not stated |
| G1 | First-period grade in Portuguese | Integer, 0 to 20 | No | Yes | After period 1 |
| G2 | Second-period grade in Portuguese | Integer, 0 to 20 | No | Yes | After period 2 |
| G3 | Final grade in Portuguese | Integer, 0 to 20. This is the prediction target. | No | No | Target |

## Notes that affect cleaning

- The codebook lists `G3` as a number from 0 to 20. It does not give a separate meaning to a final grade of 0. Those rows are kept.
- The failures description says values of 3 or more are coded as 4. The Portuguese file needs to be checked against that wording in the cleaning notebook rather than recoded in advance.
- `G1` and `G2` are strongly related to `G3` in the UCI dataset description because they are earlier grades in the same course. That is a reason to report Experiment A and Experiment B separately, not a reason to drop either experiment.
