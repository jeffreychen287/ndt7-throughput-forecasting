-- Count every snapshot, including null ElapsedTime values, while pruning unused fields.
SELECT client.Network.ASNumber AS asn, COUNT(*) AS eligible
FROM `measurement-lab.ndt.ndt7`
WHERE date = @day AND DATE(raw.Download.StartTime) = @day
  AND client.Geo.CountryCode = 'US' AND client.Network.ASNumber > 0
  AND raw.Download.UUID IS NOT NULL
  AND ARRAY_LENGTH(ARRAY(SELECT m.TCPInfo.ElapsedTime FROM UNNEST(raw.Download.ServerMeasurements) AS m)) >= 10
GROUP BY asn
ORDER BY eligible DESC, asn
