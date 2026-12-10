# Assumptions register (NB01; extended by later notebooks)
1. Prices = Distributor_Billing_Price_INR; no tax, scheme or discount; MRP is reference only.
2. Quantities are in selling units (piece / 1-litre pack / 5-litre pack / sachet); inventory is the 2026-11-20 snapshot.
3. No delivery/dispatch data exists, so no complaint can be verified; complaints are recorded and escalated.
4. No owner names exist; the address form derives from the shop name ("Sharma ji") only for known surnames, else neutral "ji".
5. All calls are simulated; contacts are synthetic IDs (TEST-00xx). No real telephony.
6. The agent cannot change prices, schemes, credit or delivery commitments.
7. The next-order quantity has no ground truth in the data; quantity sizing is a sanity-checked heuristic.
8. The data appears synthetic/near-random in places (e.g. no SKU co-ownership structure); no learned model is justified.
9. No box/carton conversion exists in the data: container quantities are always clarified with the retailer.
10. Saffola Gold is sold as 1-litre packs (README rule: 10 litres = 10 units); if the retailer also buys the 5-litre pack, the agent asks which.
11. A retailer's own reservation counts as available to that call; other open calls' reservations do not (copy-on-write inventory per run).
12. Calling hours 09:00-20:00 IST; dial only between window start+5 min and end-10 min.
