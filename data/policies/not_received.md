# Policy: Merchandise / Services Not Received (Simplified v1)

- **Dispute type**: `not_received`
- **Reason code**: `13.1` (Merchandise / Services Not Received)
- **Required checks**:
  - Dispute response deadline (`respond_by`) must not have passed.
  - Transaction billing descriptor must match a registered merchant descriptor.
  - Valid delivery proof must exist for the disputed transaction: a shipment record with `status = 'delivered'`, a non-empty `delivered_at` timestamp, and a valid `tracking_no`. Signature confirmation strengthens the case.
- **Note on missing evidence**: If no shipment record exists or tracking details are incomplete, the case should be escalated for manual investigation rather than automatically contested.
- **Submission note**: This tool prepares drafts for human review only and never submits to a bank or card network.
