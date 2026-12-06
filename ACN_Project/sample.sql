-- Count every snapshot, including null ElapsedTime values, while pruning unused fields.
SELECT client.Network.ASNumber AS asn, client.Geo.CountryCode AS country,
  server.Site AS site, date AS partition_date, TO_JSON_STRING(STRUCT(
  STRUCT(
    raw.Download.UUID AS UUID,
    raw.Download.StartTime AS StartTime,
    raw.Download.EndTime AS EndTime,
    ARRAY(
      SELECT AS STRUCT STRUCT(
        m.TCPInfo.ElapsedTime AS ElapsedTime,
        m.TCPInfo.BytesAcked AS BytesAcked,
        m.TCPInfo.RTT AS RTT,
        m.TCPInfo.RTTVar AS RTTVar,
        m.TCPInfo.BytesRetrans AS BytesRetrans
      ) AS TCPInfo
      FROM UNNEST(raw.Download.ServerMeasurements) AS m WITH OFFSET AS sample_index
      ORDER BY sample_index
    ) AS ServerMeasurements
  ) AS Download
)) AS payload
FROM `measurement-lab.ndt.ndt7`
WHERE date = @day AND DATE(raw.Download.StartTime) = @day
  AND client.Geo.CountryCode = 'US' AND client.Network.ASNumber IN UNNEST(@asns)
  AND raw.Download.UUID IS NOT NULL
  AND ARRAY_LENGTH(ARRAY(SELECT m.TCPInfo.ElapsedTime FROM UNNEST(raw.Download.ServerMeasurements) AS m)) >= 10
QUALIFY ROW_NUMBER() OVER (
  PARTITION BY client.Network.ASNumber
  ORDER BY FARM_FINGERPRINT(CONCAT('acn-2025-v1/', raw.Download.UUID)), raw.Download.UUID
) <= 200
