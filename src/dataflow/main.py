from dataflow.ingestion.csv_reader import ingest_csv
df =ingest_csv("data/csv_test_data.csv")
print(df)