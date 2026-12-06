-- Count every snapshot, including null ElapsedTime values, while pruning unused fields.
SELECT client.Network.ASNumber AS asn, client.Geo.CountryCode AS country,
  server.Site AS site, date AS partition_date, TO_JSON_STRING(STRUCT(
  STRUCT(
    raw.Upload.UUID AS UUID,
    raw.Upload.StartTime AS StartTime,
    raw.Upload.EndTime AS EndTime,
    ARRAY(
      SELECT AS STRUCT STRUCT(
        m.TCPInfo.ElapsedTime AS ElapsedTime,
        m.TCPInfo.BytesReceived AS BytesReceived
      ) AS TCPInfo
      FROM UNNEST(raw.Upload.ServerMeasurements) AS m WITH OFFSET AS sample_index
      ORDER BY sample_index
    ) AS ServerMeasurements
  ) AS Upload
)) AS payload
FROM `measurement-lab.ndt.ndt7`
WHERE date = @day AND DATE(raw.Upload.StartTime) = @day
  AND client.Geo.CountryCode = 'US' AND client.Network.ASNumber IN UNNEST(@asns)
  AND raw.Upload.UUID IS NOT NULL
  AND ARRAY_LENGTH(ARRAY(SELECT m.TCPInfo.ElapsedTime FROM UNNEST(raw.Upload.ServerMeasurements) AS m)) >= 10
QUALIFY ROW_NUMBER() OVER (
  PARTITION BY client.Network.ASNumber
  ORDER BY FARM_FINGERPRINT(CONCAT('acn-2025-v1/', raw.Upload.UUID)), raw.Upload.UUID
) <= 200
