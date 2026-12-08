# Hand audit: human vs judges

Sentences: 100 of 100 filled. Judges: gemini, opus.

| arm | filled | human_supported_pct | gemini_supported_pct | opus_supported_pct | human_vs_gemini_pct | human_vs_gemini_flag_pct | human_vs_opus_pct | human_vs_opus_flag_pct | gemini_vs_opus_pct | gemini_vs_opus_flag_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 25 | 88 | 44 | 40 | 48 | 48 | 44 | 44 | 96 | 96 |
| 2 | 25 | 96 | 88 | 96 | 84 | 84 | 92 | 92 | 92 | 92 |
| 3 | 25 | 100 | 96 | 96 | 96 | 96 | 96 | 96 | 100 | 100 |
| 5 | 25 | 100 | 96 | 100 | 96 | 96 | 100 | 100 | 96 | 96 |
| all | 100 | 96 | 81 | 83 | 81 | 81 | 83 | 83 | 96 | 96 |


Human verdict (rows) vs each judge (columns):


gemini:

| human | supported | unsupported |
| --- | --- | --- |
| supported | 79 | 17 |
| unsupported | 2 | 2 |


opus:

| human | supported | unsupported |
| --- | --- | --- |
| supported | 81 | 15 |
| unsupported | 2 | 2 |


Extra literature lines: 50 of 50 filled; relevant 49 (precision 98.0%).
